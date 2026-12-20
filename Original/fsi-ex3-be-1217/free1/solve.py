"""Example 3. First-order fixed-point FSI with a single time-dependent spatial inertia."""
import os,sys,datetime,socket,json,hashlib,resource
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
import ngsolve as ng
from config import case,radius
from geometry import QuadraticGeometry
from surface import Surface
from performance import (LinearSolverContext,configured_threads,combine_interface_and_bulk,append_rigid_body_block)
from volume_blocks import VolumeForms
from block_solver import csr_matrix

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def publish(p,obj):
    path=Path(p)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)
def action(k,x):
    a=ng.BaseVector(np.ascontiguousarray(x))
    b=ng.BaseVector(k*a)
    return b.FV().NumPy().copy()
def prescribed(t):
    return np.pi*np.array([min(2*t,1.),0.,min(t,1.)])

host=socket.gethostname().split('.')[0]
assert (host,case) in [('ws7','S1'),('ws7','S4'),('ws8','S2'),('ws8','S3')]
root=Path.home()/'fsi-ex3-be-1217'/'runs'/'ex3_be_1217'/f'{case}-{host}'
assert Path.cwd()==root/'BE1'
threads=configured_threads()
assert len(os.sched_getaffinity(0))==threads
ng.SetNumThreads(threads)
np.random.seed(812)
N=int(sys.argv[1])
assert N>=160
dt=.025
mu=.01
meshfile=Path('mesh/reference.vol')
info=read('mesh/mesh.json')
assert info['case']==case and info['radius']==radius and sha(meshfile)==info['sha']
assert info['density']==10000 and info['blade']==sha(Path(__file__).with_name('RO2.msh'))
I0=np.asarray(info['I0'])
eigs=np.linalg.eigvalsh(I0)
assert eigs.min()>0 and np.allclose(eigs,[.00187335,.00187416,.00317608],rtol=1e-4,atol=0)
mesh=ng.Mesh(str(meshfile))
materials=['mat_int','mat_ext']
vs=[ng.Compress(ng.VectorH1(mesh,order=2,definedon=m,dirichlet=b)) for m,b in zip(materials,['body','wall'])]
ps=[ng.Compress(ng.H1(mesh,order=1,definedon=m)) for m in materials]
V,P=vs[0]*vs[1],ps[0]*ps[1]
C=ng.NumberSpace(mesh)
fes=V*P*C
U=ng.GridFunction(V)
nv=V.ndof
free=np.asarray(list(fes.FreeDofs()),dtype=bool)
wall=np.asarray(list(vs[0].GetDofs(mesh.Boundaries('body'))),dtype=bool)
assert wall.any() and not free[:vs[0].ndof][wall].any()
print('SPACES',case,now(),mesh.ne,fes.ndof,flush=True)
geo=QuadraticGeometry(mesh)
assert abs(geo.volume+info['solid_volume']-.027)<1e-10
hV=(geo.volume/mesh.ne)**(1/3)
print('GEOMETRY',now(),geo.lower,geo.volume,flush=True)
surf=Surface(mesh,V,P,geo)
meta=dict(case=case,host=host,mesh=info,dt=dt,release_step=80,rho_f=1.,rho_s=10000.,mu=mu,alpha=0.,
          scheme='BE',geometry='P2 sliding sphere, original blade, flat cube',radius=radius,quadrature='7x7 Duffy',
          hV=hV,ne=mesh.ne,ndof=fes.ndof,ndof_free_phase=fes.ndof+3,volume=geo.volume,
          min_relative_jacobian=geo.lower,blocks=[s.ndof for s in vs+ps]+[1],
          source=Path('source.commit').read_text().strip(),lib=sha('lib.sha256'),settings=sha('settings'),
          ngsolve=ng.__version__,numpy=np.__version__,scipy=scipy.__version__,python=sys.version,threads=threads)
step0=0
R=np.eye(3)
omega=np.zeros(3)
total=0.
Path('fields').mkdir(exist_ok=True)
if Path('input.json').exists():
    assert read('input.json')==meta
else:
    assert not list(Path('fields').glob('step*.npz'))
    publish('input.json',meta)
if Path('free.commit').exists():
    assert meta['source']=='1bf12f675b6824a941265dd63530641f96ff60c2'
    meta=dict(meta,driven_source=meta['source'],source=Path('free.commit').read_text().strip())
    if Path('free-input.json').exists():
        assert read('free-input.json')==meta
    else:
        assert read('state.json')['step']==80 and not Path('fields/step0081.npz').exists()
        publish('free-input.json',meta)
if Path('state.json').exists():
    state=read('state.json')
    step0=state['step']
    assert step0<N and state['t']==step0*dt
    with np.load(state['field']) as f:
        expected=meta.get('driven_source',meta['source']) if step0<=80 else meta['source']
        assert int(f['step'])==step0 and str(f['source'])==expected and str(f['mesh'])==info['sha']
        R=f['R']; omega=f['omega']; total=float(f['energy'])
        U.vec.FV().NumPy()[:]=f['solution'][:nv]
        assert np.allclose(R@I0@R.T,f['inertia'],rtol=1e-12,atol=1e-15)
    print('RESTART',step0,now(),flush=True)
geo.place(R,omega)
forms=VolumeForms(fes,V,P,C,U,geo.w,dt,mu,ng.CF((0,0,0)),ng.CF(0),ng.CF(0))
lifts=[ng.GridFunction(vs[0]) for _ in range(3)]
x=ng.CF((ng.x,ng.y,ng.z))
fields=[ng.Cross(ng.CF(tuple(e)),x) for e in np.eye(3)]
def lift():
    L=np.zeros((fes.ndof,3))
    for i,(g,f) in enumerate(zip(lifts,fields)):
        g.Interpolate(f,definedon=mesh.Boundaries('body'))
        L[:vs[0].ndof,i][wall]=g.vec.FV().NumPy()[wall]
    assert not np.any(L[free]) and np.all(np.linalg.norm(L,axis=0)>0)
    return L
def energy():
    return .5*sum(float(ng.Integrate(ng.InnerProduct(g,g),mesh,definedon=mesh.Materials(m),order=8))
                  for g,m in zip(U.components,materials))
def verify_pressure(K):
    block=csr_matrix(K)[:nv,nv:nv+P.ndof][free[:nv]]
    norms=np.sqrt(np.asarray(block.power(2).sum(axis=0)).ravel())
    assert norms.min()>0 and np.isfinite(norms).all()
    return float(norms.min())
print('BEGIN',now(),case,step0,N,info['sha'],flush=True)
with ng.TaskManager():
    for a in (forms.mass,forms.mean_column,forms.mean_row): a.Assemble()
    solver=None
    for step in range(step0+1,N+1):
        tic=perf_counter()
        t=step*dt
        is_free=step>80
        if solver is None or step==81:
            solver=LinearSolverContext(mesh,vs,ps,dt,mu)
            assert solver.mode=='upper-amg' and not solver.solver.fallback
        prev=omega.copy()
        oldI=R@I0@R.T
        if step==81:
            assert np.allclose(prev,prescribed(2.)) and abs(total-energy()-.5*prev@oldI@prev)<1.e-12
        rate=prev if is_free else prescribed(t)
        forms.old_rhs.Assemble()
        b=forms.old_rhs.vec.FV().NumPy().copy()
        inc=Rotation.from_rotvec(dt*rate).as_matrix()
        R=inc@R
        I=R@I0@R.T
        assert np.max(np.abs(np.linalg.eigvalsh(I)-eigs))<1.e-13 and np.linalg.det(R)>0
        assert np.linalg.norm(I-inc@oldI@inc.T)<1.e-14
        geo.place(R,rate)
        A,err=surf.assemble(R,U.vec.FV().NumPy(),mu,hV,fes.ndof,threads)
        iface=float(A.fsi_assembly_stats['interface_seconds'])
        assert err<1e-9 and np.isfinite(A.data).all()
        if step in (1,81):
            skew=float(np.linalg.norm((A+A.T).data)/np.linalg.norm(A.data))
            assert skew<1e-12
        for a in (forms.momentum,forms.gradient,forms.divergence): a.Assemble()
        bulk=(forms.mass,forms.momentum,forms.gradient,forms.divergence,forms.mean_column,forms.mean_row)
        K=combine_interface_and_bulk(A,[a.mat for a in bulk],offsets=forms.offsets)
        del A
        L=lift()
        if step in (1,81):
            pmin=verify_pressure(K)
            publish(f'check{step}.json',dict(pressure_min_column=pmin,skew_defect=skew,area_error=float(err),
                        omega_previous=prev.tolist(),inertia_previous=oldI.tolist(),inertia=I.tolist(),eigenvalues=eigs.tolist()))
        if is_free:
            cols=np.column_stack([action(K,v) for v in L.T])
            rows=np.vstack([action(K.T,v) for v in L.T])
            if step==81:
                ref=csr_matrix(K)
                for u,v in [(cols,ref@L),(rows.T,ref.T@L)]:
                    assert np.linalg.norm(u-v)<=1e-11*np.linalg.norm(v)
                del ref
            gyro=np.cross(np.eye(3),I@prev).T
            op=append_rigid_body_block(K,cols,rows,L.T@cols+I/dt+gyro)
            rhs=np.r_[b,L.T@b+I@prev/dt]
            mask=np.concatenate((free,np.ones(3,dtype=bool)))
            assert len(mask)==op.height==op.width==rhs.size==fes.ndof+3
        else:
            op=K
            rhs=b-action(K,L@rate)
            mask=free
        ts=perf_counter()
        print('ASSEMBLED',step,now(),ts-tic,'area',float(err),flush=True)
        coeff=solver.solve(op,rhs,mask)
        st=solver.stats[-1]
        rel=float(np.linalg.norm((action(op,coeff)-rhs)[mask])/np.linalg.norm(rhs[mask]))
        assert np.isfinite(coeff).all() and not st['fallback'] and rel<2e-12,rel
        done=perf_counter()
        omega=coeff[-3:].copy() if is_free else rate.copy()
        sol=(coeff[:-3] if is_free else coeff)+L@omega
        U.vec.FV().NumPy()[:]=sol[:nv]
        fluid=energy()
        rigid=.5*omega@I@omega
        diff=fluid+rigid-total
        total=fluid+rigid
        # Reaction on the solid from the fluid equations with rigid wall tests.
        torque=L.T@(b-action(K,sol))
        angular=I@omega
        accel=I@(omega-prev)/dt
        gyro_torque=np.cross(omega,I@prev)
        rigid_rhs=accel+gyro_torque
        balance=float(np.linalg.norm(rigid_rhs-torque))
        assert not is_free or (balance<1e-10 and diff<=1e-10*total),(step,balance,diff)
        fn=Path('fields')/f'step{step:04d}.npz'
        tmp=fn.with_suffix('.tmp.npz')
        np.savez(tmp,step=step,t=t,solution=sol,omega=omega,R=R,inertia=I,energy=total,
                 torque=torque,mesh=info['sha'],source=meta['source'])
        tmp.replace(fn)
        row=dict(step=step,t=t,dt=dt,free=is_free,omega=omega.tolist(),angular_speed=float(np.linalg.norm(omega)),
                 R=R.tolist(),inertia=I.tolist(),angular_momentum=angular.tolist(),fluid=fluid,rigid=float(rigid),
                 energy=float(total),energy_change=float(diff),torque=torque.tolist(),torque_inertia=accel.tolist(),
                 torque_gyro=gyro_torque.tolist(),torque_balance=balance,angular_momentum_rate=((angular-oldI@prev)/dt).tolist(),
                 iterations=int(st['iterations']),true_residual=rel,area_error=float(err),nodes=int(surf.nodes),
                 interface=iface,assembly=ts-tic,solve=done-ts,setup=float(st['setup_seconds']),
                 peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576,
                 seconds=perf_counter()-tic,field=str(fn),at=now())
        publish(fn.with_suffix('.json'),row)
        publish('state.json',row)
        print('STEP',step,t,now(),row['iterations'],rel,total,diff,balance,row['seconds'],flush=True)
        del K,op
rows=[read(f'fields/step{j:04d}.json') for j in range(1,N+1)]
assert all(r['step']==i and r['t']==i*dt and Path(r['field']).stat().st_size>0 for i,r in enumerate(rows,1))
assert rows[79]['t']==2. and rows[159]['t']==4.
for j in (80,84,92,160,N):
    with np.load(rows[j-1]['field']) as f:
        assert f['solution'].size==fes.ndof and int(f['step'])==j and np.isfinite(f['solution']).all()
publish(f'result{N}.json',dict(status='complete',last=rows[-1],meta=meta,
        max_free_delta_E=max(r['energy_change'] for r in rows[80:]),
        max_free_torque_defect=max(r['torque_balance'] for r in rows[80:])))
