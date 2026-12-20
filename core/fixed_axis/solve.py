"""First-order paper runs. CPU, native overlay, no jump penalty or full LU."""
from model import (case,mesh,ng,np,info,vs,ps,meta,V,P,C,fes,U,geo,surf,mu,hV,root,rotation,
                   threads,materials,inflow,sha,publish)
from pathlib import Path
import datetime, os, sys, json, resource, subprocess
from time import perf_counter
import scipy.sparse as sp
from performance import combine_interface_and_bulk,LinearSolverContext
from volume_blocks import VolumeForms
from block_solver import csr_matrix
import upper_amg_solver

assert Path(upper_amg_solver.__file__).resolve().parent==Path(__file__).resolve().parents[1]
checks=json.loads((root/os.environ['CHECK_DIR']/'verified.json').read_text())
assert checks['meta']==meta and len(checks['checks'])==3
assert all(row['area_relative_error']<1e-9 and row['skew']<1e-12 for row in checks['checks'])
N=400 if inflow else 180
inertia=0. if inflow else 6200*5.286793182707107e-10
nv=V.ndof
free=np.array(list(fes.FreeDofs()),dtype=bool)
wall=np.array(list(vs[0].GetDofs(mesh.Boundaries('RO'))),dtype=bool)
assert wall.any() and not free[:vs[0].ndof][wall].any()
inlets=[]
inlet=ng.GridFunction(fes)
if inflow:
    profile=ng.CF((0.,0.,0.4*(1-(ng.x**2+ng.y**2)/.14**2)))
    for i,label in enumerate(['IZmin','OZmin']):
        reg=mesh.Boundaries(label)
        selector=np.array(list(vs[i].GetDofs(reg)),dtype=bool)
        g=inlet.components[i]
        g.Interpolate(profile,definedon=reg)
        ids=np.array(list(vs[i].GetDofs(mesh.Boundaries('CY' if i else 'RO'))),dtype=bool)
        g.vec.FV().NumPy()[~selector|ids]=0.
        assert np.linalg.norm(g.vec.FV().NumPy())>0
    U.vec.FV().NumPy()[:]=inlet.vec.FV().NumPy()[:nv]
    vin=ng.CoefficientFunction((0,0,1))
    u0,u1=V.TrialFunction()
    v0,v1=V.TestFunction()
    outlet=ng.BilinearForm(V,check_unused=False)
    for u,v,prev,name in [(u0,v0,U.components[0],'IZmax'),(u1,v1,U.components[1],'OZmax')]:
        outlet+=.5*prev[2]*ng.InnerProduct(u,v)*ng.ds(definedon=mesh.Boundaries(name),bonus_intorder=3)
gwall=ng.GridFunction(vs[0])
rigid=ng.CF((-ng.y,ng.x,0.))
def wall_vector():
    gwall.Interpolate(rigid,definedon=mesh.Boundaries('RO'))
    z=np.zeros(fes.ndof)
    z[:vs[0].ndof][wall]=gwall.vec.FV().NumPy()[wall]
    assert np.linalg.norm(z)>0 and not np.any(z[free])
    return z

def action(k,x,transpose=False):
    a=ng.BaseVector(x)
    b=ng.BaseVector((k.T if transpose else k)*a)
    return b.FV().NumPy().copy()

def body_matrix(k,z,dt):
    # Restrict the fluid test and trial functions to u_0 + omega*z.
    col=action(k,z)
    row=action(k,z,True)
    corner=float(z@col)+inertia/dt
    ii=np.flatnonzero(col)
    jj=np.flatnonzero(row)
    m=len(z)
    tail=sp.coo_matrix((np.r_[col[ii],row[jj],corner],
            (np.r_[ii,np.full(len(jj)+1,m)],np.r_[np.full(len(ii),m),jj,m])),shape=(m+1,m+1)).tocsr()
    return combine_interface_and_bulk(tail,[k],offsets=[(0,0)])

def energy():
    return .5*sum(float(ng.Integrate(ng.InnerProduct(u,u),mesh,definedon=mesh.Materials(m),order=8))
                  for u,m in zip(U.components,materials))

def instant():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def store_state(step,data):
    fn=Path('fields')/f'step{step:04d}.npz'
    tmp=fn.with_suffix('.tmp.npz')
    np.savez(tmp,**data)
    tmp.replace(fn)
    return fn
Path('fields').mkdir(exist_ok=True)
meta.update(inertia=inertia,rho_s=None if inflow else 6200,steps=N,scheme='BE',time_steps=([.025]*400 if inflow else [.025]*80+[.02]*100),
            source=Path('source.commit').read_text().strip(),source_lib=sha('lib.sha256'),solver='upper-amg',jump_penalty=0.,
            free_fluid_dofs=int(free.sum()),free_rotation=not inflow)
step0=0
omega=0.
theta=0.
total=0.
if Path('state.json').exists():
    assert meta==json.loads(Path('input.json').read_text())
    last=json.loads(Path('state.json').read_text())
    step0=last['step']
    with np.load(last['field']) as state:
        assert int(state['step'])==step0 and str(state['mesh'])==info['sha'] and str(state['source'])==meta['source']
        U.vec.FV().NumPy()[:]=state['solution'][:nv]
        omega,theta,total=map(float,[state['omega'],state['theta'],state['energy']])
    print('Resuming',step0,instant(),flush=True)
else:
    assert not list(Path('fields').glob('step*.npz'))
    publish('input.json',meta)
print('BEGIN',instant(),'step',step0,'alpha=0',meta['ndof'],'total steps',N,flush=True)
dt=None
with ng.TaskManager():
    geo.place(rotation(theta),[0,0,omega])
    for step in range(step0+1,N+1):
        tick=perf_counter()
        is_free=not inflow and step>80
        t=(2+(step-80)*.02) if is_free else step*.025
        tau=.02 if is_free else .025
        if tau!=dt:
            dt=tau
            vol=VolumeForms(fes,V,P,C,U,geo.w,dt,mu,ng.CF((0,0,0)),ng.CF(0),ng.CF(0))
            solver=LinearSolverContext(mesh,vs,ps,dt,mu)
            assert solver.mode=='upper-amg' and not solver.solver.fallback
            vol.mass.Assemble()
            if not inflow:
                vol.mean_column.Assemble()
                vol.mean_row.Assemble()
            print('PHASE',instant(),step,dt,'free',is_free,flush=True)
        # With a prescribed rotation use the original end-step angular speed.
        # At release use the previous coupled angular speed for the ALE map.
        rate=omega if is_free else np.pi*min(t,1.)
        vol.old_rhs.Assemble()
        b=vol.old_rhs.vec.FV().NumPy().copy()
        theta+=rate*dt
        rot=rotation(theta)
        geo.place(rot,[0.,0.,rate])
        A,areaerr=surf.assemble(rot,U.vec.FV().NumPy(),mu,hV,fes.ndof,threads)
        interface=float(A.fsi_assembly_stats['interface_seconds'])
        assert areaerr<1.e-9 and np.isfinite(A.data).all()
        for f in (vol.momentum,vol.gradient,vol.divergence):
            f.Assemble()
        forms=[vol.mass,vol.momentum,vol.gradient,vol.divergence]
        offsets=vol.offsets.copy()
        if inflow:
            outlet.Assemble()
            forms.append(outlet)
            offsets.append((0,0))
        else:
            forms.extend([vol.mean_column,vol.mean_row])
        K=combine_interface_and_bulk(A,[f.mat for f in forms],offsets=offsets)
        del A
        z=wall_vector()
        if is_free:
            K=body_matrix(K,z,dt)
            rhs=np.r_[b,z@b+(inertia/dt)*omega]
            mask=np.r_[free,True]
        else:
            trace=inlet.vec.FV().NumPy()+rate*z
            rhs=b-action(K,trace)
            mask=free
        ts=perf_counter()
        print('ASSEMBLED',instant(),step,'area',float(areaerr),'seconds',ts-tick,flush=True)
        coeff=solver.solve(K,rhs,mask)
        st=solver.stats[-1]
        rel=float(np.linalg.norm((action(K,coeff)-rhs)[mask])/np.linalg.norm(rhs[mask]))
        assert not st['fallback'] and rel<1e-10 and np.isfinite(coeff).all(),rel
        solved=perf_counter()
        if is_free:
            omega=float(coeff[-1])
            field=coeff[:-1]+omega*z
        else:
            omega=float(rate)
            field=coeff+trace
        U.vec.FV().NumPy()[:]=field[:nv]
        fluid=energy()
        prev=total
        total=fluid+.5*inertia*omega**2
        diff=total-prev
        assert not is_free or diff<=1.e-10*max(prev,1.e-16),(step,prev,total)
        row=dict(step=step,t=t,theta=float(theta),omega=omega,fluid=fluid,energy=total,
            energy_change=diff if step>1 else None,free=is_free,dt=dt,iterations=int(st['iterations']),
            true_residual=rel,area_error=float(areaerr),nodes=int(surf.nodes),alpha=0,
            interface=interface,assembly=ts-tick,solve=solved-ts,setup=float(st['setup_seconds']),
            peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576)
        if inflow:
            for name,labels in [('flow_in',('IZmin','OZmin')),('flow_out',('IZmax','OZmax'))]:
                row[name]=sum(float(ng.Integrate(u[2],mesh,ng.BND,definedon=mesh.Boundaries(bd),order=6)) for u,bd in zip(U.components,labels))
        fn=store_state(step,dict(step=step,solution=field,t=t,theta=theta,omega=omega,
                       energy=total,mesh=info['sha'],source=meta['source']))
        row.update(seconds=perf_counter()-tick,field=str(fn),at=instant())
        publish(fn.with_suffix('.json'),row)
        publish('state.json',row)
        print('STEP',json.dumps(row),flush=True)
        del K
last=json.loads(Path('state.json').read_text())
assert last['step']==N and last['t']==(10 if inflow else 4)
assert all((Path('fields')/f'step{j:04d}.{ext}').stat().st_size>0 for j in range(1,N+1) for ext in ('npz','json'))
publish('result.json',dict(status='complete',last=last,meta=meta))
