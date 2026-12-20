"""Unforced rigid-body balance coupled to the manufactured Navier--Stokes flow."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import ngsolve as ng
import numpy as np
from scipy.spatial.transform import Rotation
from performance import LinearSolverContext, combine_interface_and_bulk, configured_threads, append_rigid_body_block
from volume_blocks import VolumeForms
from spherical_overlay import SphereOverlay
from native_interface import NativeInterfacePlan
from trace_mesh import CylinderTrace

MU=.1
KAPPA=225/3616
I0=np.pi/160*np.diag([13.,20.,25.])
xyz=(ng.x,ng.y,ng.z)
x=ng.CF(xyz)
def mat(rows):
    return ng.CF(tuple(rows),dims=(3,3))
def exact(t, sine=False):
    c,s=ng.cos(t),ng.sin(t)
    R=mat((c,-s*c,s*s,s,c*c,-c*s,0,s,c))
    omega=ng.CF((c,s,1))
    D=mat((1,0,0,0,16/9,0,0,0,4))
    X=R.trans*x
    F=ng.InnerProduct(X,D*X)-1
    amplitude=ng.sin(t) if sine else 1
    u=ng.Cross(omega,x)+amplitude*KAPPA*F*(R*ng.Cross(ng.CF((1,0,0)),D*X))
    p=(amplitude-s*c)*X[1]*X[2]+(2/3)*c*X[2]*X[0]+(18/7)*s*X[0]*X[1]
    gu=mat(u[i].Diff(z) for i in range(3) for z in xyz)
    lap=ng.CF(tuple(sum(u[i].Diff(z).Diff(z) for z in xyz) for i in range(3)))
    f=u.Diff(t)+gu*u-MU*lap+ng.CF(tuple(p.Diff(z) for z in xyz))
    return u,p,gu,f.Compile()
def arr(v):
    return v.FV().NumPy()
def action(K,v):
    # The NumPy view borrows the output buffer. Keep target alive until the copy returns.
    source = K.CreateRowVector()
    arr(source)[:] = v
    target = K.CreateColVector()
    K.Mult(source, target)
    return arr(target).copy()
def atomic_json(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)
def run(level,N,stop,field_stride=0,draft_affine=False,isoparametric=False,sine=False):
    nthreads=configured_threads()
    ng.SetNumThreads(nthreads)
    path=Path(f'meshes/L{level}.vol')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    meta=json.loads(path.with_name('levels.json').read_text())[str(level)]
    h=meta['maxh']
    results_dir = 'results_draft_affine' if draft_affine else 'results'
    if isoparametric or sine:
        if not draft_affine or (sine and N%4):
            raise ValueError('Use interpolated boundary data and an integral number of time steps')
        results_dir = ('results_standard_p2' if isoparametric else 'results_affine') + ('_sine' if sine else '_paper')
    last=N//4 if sine else N
    penalty = 0.0 if draft_affine else 1.0
    out=Path(results_dir)/f'L{level}_N{N}'
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    version_file = out / 'rigid_action_version'
    version = 'draft-affine-alpha0-interpolate-v1' if draft_affine else 'owned-ngsolve-vectors-v1'
    if isoparametric:
        version='standard-p2-v1'
    if version_file.exists():
        if version_file.read_text().strip() != version:
            raise RuntimeError(f'Incompatible rigid coupling in {out}')
    elif any((out / name).exists() for name in ('checkpoint.npz', 'history.json', 'result.json')):
        raise RuntimeError(f'Legacy rigid coupling in {out}. Run from zero in a separate results directory.')
    else:
        version_file.write_text(version + '\n')
    if (out/'result.json').exists():
        assert json.loads((out/'result.json').read_text())['mesh_sha256']==sha
        return
    m=ng.Mesh(str(path)); dt=1/N
    mats=['mat_int','mat_ext']
    vs=[ng.Compress(ng.VectorH1(m,order=2,definedon=k,dirichlet=bc)) for k,bc in zip(mats,['body','wall'])]
    ps=[ng.Compress(ng.H1(m,order=1,definedon=k)) for k in mats]
    V,P,C=vs[0]*vs[1],ps[0]*ps[1],ng.NumberSpace(m)
    fes=V*P*C
    assert fes.ndof+3==meta['ndof'],(fes.ndof,meta)
    free=ng.BitArray(list(fes.FreeDofs())+[True]*3)
    U=ng.GridFunction(V); sol=ng.GridFunction(fes); lift=ng.GridFunction(fes)
    if isoparametric:
        from standard_p2.geometry import QuadraticGeometry
        geometry=QuadraticGeometry(m)
        place,w=geometry.place,geometry.w
        meta.update(h_vol=(geometry.volume/m.ne)**(1/3),min_relative_jacobian_bound=geometry.lower,
                    geometry='standard-P2',penalty=penalty)
    else:
        ale=ng.Compress(ng.VectorH1(m,order=1,definedon=mats[0]))
        disp,w=ng.GridFunction(ale),ng.GridFunction(ale)
        inner_region=m.Materials('mat_int')
        def place(R,omega):
            m.UnsetDeformation()
            y=mat(R.ravel())*x
            disp.Set(y-x,definedon=inner_region)
            w.Set(ng.Cross(ng.CF(tuple(omega)),y),definedon=inner_region)
            m.SetDeformation(disp)
    t=ng.Parameter(0)
    u,p,gu,f=exact(t,sine)
    forms=VolumeForms(fes,V,P,C,U,w,dt,MU,ng.CF((0,0,0)),ng.CF(0),ng.CF(0),**({"bonus_order":4} if isoparametric else {}))
    source=ng.LinearForm(V)
    vi,vo=V.TestFunction()
    source+=ng.InnerProduct(f,vi+vo)*ng.dx(bonus_intorder=5)
    ctx=LinearSolverContext(m,vs,ps,dt,MU)
    assert ctx.mode=='upper-amg' and os.environ['FSI_UPPER_FALLBACK']=='0'
    coords=np.array([v.point for v in m.vertices])
    if field_stride:
        cells=list(m.Elements(ng.VOL))
        centers=coords[[[v.nr for v in e.vertices] for e in cells]].mean(axis=1)
        wall_band=(np.linalg.norm(centers/[1.,.75,.5],axis=1)<1.25) & np.array([e.mat=='mat_int' for e in cells])
        h1_integrands=[]
        for field in sol.components[:2]:
            dv=field-u
            dg=ng.grad(field)-gu
            h1_integrands.append((ng.InnerProduct(dv,dv)+ng.InnerProduct(dg,dg)).Compile())
    inner,outer=[CylinderTrace(m,V,P,V.ndof,[label]) for label in ('slide_i','slide_o')]
    outerfaces,_,co=outer.geometry(coords)
    if isoparametric:
        co=geometry.coefficients(outer,co,np.eye(3))
        inner_offsets=geometry.offsets(inner.vertices)
    sphere=SphereOverlay(outerfaces,1.5,quadrature_order=6,backend='cpp')
    coupling=NativeInterfacePlan()
    R=np.eye(3); omega=np.array([1.,0.,1.]); start=0
    if draft_affine:
        for part,material in zip(U.components,mats):
            part.Interpolate(u,definedon=m.Materials(material))
        # On planar chords the analytic fluid trace can differ from rigid no-slip.
        for part,space,label,target in zip(U.components,vs,('body','wall'),
                                         (ng.Cross(ng.CF(tuple(omega)),x),u)):
            boundary=m.Boundaries(label)
            trace=ng.GridFunction(space)
            trace.Interpolate(target,definedon=boundary)
            fixed=np.array(list(space.GetDofs(boundary)),dtype=bool)
            arr(part.vec)[fixed]=arr(trace.vec)[fixed]
    else:
        for part in U.components:part.Set(u)
    history=[]
    if (out/'checkpoint.npz').exists():
        with np.load(out/'checkpoint.npz') as cp:
            assert str(cp['sha'])==sha and int(cp['N'])==N
            start=int(cp['step']); R=cp['R']; omega=cp['omega']; arr(U.vec)[:]=cp['U']
        history=json.loads((out/'history.json').read_text())[:start]
        assert len(history)==start
    print(dict(level=level,N=N,threads=nthreads,start=start,**meta),flush=True)
    lifts=[ng.GridFunction(fes) for _ in range(3)]
    for form in (forms.mass,forms.mean_row,forms.mean_column): form.Assemble()
    place(R,omega)
    for step in range(start+1,min(stop or last,last)+1):
        tic=perf_counter()
        forms.old_rhs.Assemble()
        R=Rotation.from_rotvec(dt*omega).as_matrix()@R
        place(R,omega)
        t.Set(step*dt)
        faces,_,ci=inner.geometry(coords@R.T)
        if isoparametric:
            ci=np.column_stack([ci.reshape(-1,16),(inner_offsets@R.T).reshape(-1,18)])
        q=sphere.quadrature(faces)
        area_error=abs(q.weights.sum()/(9*np.pi)-1)
        assert area_error<1e-7,area_error
        M=coupling.assemble(q,ci,co,inner.velocity_dofs,outer.velocity_dofs,inner.pressure_dofs,outer.pressure_dofs,
                            arr(U.vec),1.5,MU,h,fes.ndof,penalty=penalty,threads=nthreads)
        for form in (forms.momentum,forms.gradient,forms.divergence,source):form.Assemble()
        bulk=(forms.mass,forms.momentum,forms.gradient,forms.divergence,forms.mean_column,forms.mean_row)
        K=combine_interface_and_bulk(M,[g.mat for g in bulk],offsets=forms.offsets)
        for e,g in zip(np.eye(3),lifts):
            rigid_trace=ng.Cross(ng.CF(tuple(e)),x)
            if draft_affine:
                g.components[0].Interpolate(rigid_trace,definedon=m.Boundaries('body'))
            else:
                g.components[0].Set(rigid_trace,definedon=m.Boundaries('body'))
        L=np.column_stack([arr(g.vec) for g in lifts])
        cols=np.column_stack([action(K,v) for v in L.T])
        rows=np.vstack([action(K.T,v) for v in L.T])
        product_audit = {}
        if os.environ.get('FSI_CHECK_RIGID_PRODUCTS') == '1':
            from block_solver import csr_matrix
            ref = csr_matrix(K)
            absolute = relative = 0.
            for computed, expected in ((cols, ref @ L), (rows.T, ref.T @ L)):
                diff = np.linalg.norm(computed - expected, axis=0)
                scale = np.maximum(np.linalg.norm(expected, axis=0), 1.)
                absolute = max(absolute, float(diff.max()))
                relative = max(relative, float((diff / scale).max()))
            if not relative < 2e-12:
                raise RuntimeError(f'Rigid coupling matrix product mismatch: {relative}')
            product_audit = dict(rigid_action_abs=absolute, rigid_action_rel=relative)
        I=R@I0@R.T
        skew=np.cross((I@omega)[None,:],np.eye(3)).T
        augmented=append_rigid_body_block(K,cols,rows,L.T@cols+I/dt-skew)
        if draft_affine:
            lift.components[1].Interpolate(u,definedon=m.Boundaries('wall'))
        else:
            lift.components[1].Set(u,definedon=m.Boundaries('wall'))
        rhs=arr(forms.old_rhs.vec).copy()-action(K,arr(lift.vec))
        rhs[:V.ndof]+=arr(source.vec)
        b=np.r_[rhs,L.T@rhs+I@omega/dt]
        z=ctx.solve(augmented,b,free)
        omega=z[-3:].copy()
        arr(sol.vec)[:]=z[:-3]+arr(lift.vec)+L@omega
        arr(U.vec)[:]=arr(sol.vec)[:V.ndof]
        st=ctx.stats[-1]
        assert not st.get('fallback',False) and st['relative_residual']<2e-10,st
        time=step*dt
        rex=(Rotation.from_rotvec([0,0,time])*Rotation.from_rotvec([time,0,0])).as_matrix()
        row=dict(step=step,t=time,omega=omega.tolist(),omega_error=float(np.linalg.norm(omega-[np.cos(time),np.sin(time),1])),
                 orientation_error=Rotation.from_matrix(R@rex.T).magnitude(),iterations=st['iterations'],
                 true_residual=st['relative_residual'],seconds=perf_counter()-tic,area_error=float(area_error),**product_audit)
        if field_stride and (step==1 or step%field_stride==0 or step==N):
            squared=sum(np.asarray(ng.Integrate(cf,m,definedon=m.Materials(k),order=8,element_wise=True)).copy()
                        for cf,k in zip(h1_integrands,mats))
            row.update(u_H1=float(np.sqrt(squared.sum())),wall_u_H1=float(np.sqrt(squared[wall_band].sum())))
        history.append(row)
        atomic_json(out/'history.json',history)
        print(row,flush=True)
        if step in (1,stop,last) or step%8==0:
            np.savez(out/'next.npz',step=step,N=N,sha=sha,R=R,omega=omega,U=arr(U.vec))
            (out/'next.npz').replace(out/'checkpoint.npz') if step<last else None
        if step==last:
            def integrate(cf,i):
                return ng.Integrate(cf.Compile() if hasattr(cf,'Compile') else cf,m,definedon=m.Materials(mats[i]),order=10)
            dp=[sol.components[i+2]-p for i in range(2)]
            mean=sum(integrate(dp[i],i) for i in range(2))/sum(integrate(1,i) for i in range(2))
            p2=sum(integrate((dp[i]-mean)**2,i) for i in range(2))
            eu=eg=0.
            for i in range(2):
                diff=sol.components[i]-u
                grad=ng.grad(sol.components[i])-gu
                eu+=integrate(ng.InnerProduct(diff,diff),i)
                eg+=integrate(ng.InnerProduct(grad,grad),i)
            errors=dict(u_H1=float(np.sqrt(eu+eg)),u_L2=float(np.sqrt(eu)),p_L2=float(np.sqrt(p2)),
                        omega=row['omega_error'],orientation=row['orientation_error'])
            if isoparametric:
                slide_vertices=np.unique(np.concatenate([inner.groups[0].ravel(),outer.groups[0].ravel()]))
                tets=np.array([[v.nr for v in el.vertices] for el in m.Elements(ng.VOL)])
                near=np.any(np.isin(tets,slide_vertices),axis=1)
                squared=np.zeros(m.ne)
                for i in range(2):
                    dv=sol.components[i]-u
                    dg=ng.grad(sol.components[i])-gu
                    density=ng.InnerProduct(dv,dv)+ng.InnerProduct(dg,dg)
                    squared+=np.asarray(ng.Integrate(density,m,definedon=m.Materials(mats[i]),order=10,element_wise=True))
                assert np.isclose(squared.sum(),eu+eg,rtol=1e-8,atol=1e-14)
                errors.update(u_H1_sliding=float(np.sqrt(squared[near].sum())),
                              u_H1_rest=float(np.sqrt(squared[~near].sum())))
            np.save(out/'final.npy',arr(sol.vec))
            atomic_json(out/'result.json',dict(meta,level=level,N=N,T=time,mesh_sha256=sha,errors=errors))
            (out/'next.npz').replace(out/'checkpoint.npz')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('level',type=int);parser.add_argument('N',type=int);parser.add_argument('--stop',type=int)
    parser.add_argument('--field-stride',type=int,default=0)
    parser.add_argument('--draft-affine',action='store_true',
                        help='Use interpolated velocity data with rigid wall trace and zero interface penalty.')
    parser.add_argument('--standard-p2',action='store_true')
    parser.add_argument('--sine-quarter',action='store_true')
    a=parser.parse_args()
    # Old, already-running queue shells still hold their original list in memory.
    delegation=Path(__file__).resolve().parent/f'delegated-L{a.level}_N{a.N}'
    if delegation.is_file():
        print(f'This trajectory is assigned to {delegation.read_text().strip()}.',flush=True)
        raise SystemExit(0)
    ng.SetNumThreads(configured_threads())
    with ng.TaskManager():run(a.level,a.N,a.stop,a.field_stride,a.draft_affine,a.standard_p2,a.sine_quarter)
