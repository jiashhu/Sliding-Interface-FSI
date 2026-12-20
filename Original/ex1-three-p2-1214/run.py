"""Example 1, three sliding interfaces, prescribed rotation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import ngsolve as ng
import numpy as np
import netgen.meshing as nm

from config import kind, bcs, radius as RADIUS
HEIGHT = 0.08
T = 1.25
MU = 0.01
OMEGA = np.pi

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--level', type=int,required=True)
parser.add_argument('--steps', type=int, required=True)
parser.add_argument('--stop-after', type=int)
parser.add_argument('--directory', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parent/'package'))
from geometry import QuadraticGeometry
from surface import Surface
from performance import LinearSolverContext, combine_interface_and_bulk, configured_threads
from volume_blocks import VolumeForms

def publish(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def exact_fields(t):
    x,y,z=ng.x,ng.y,ng.z
    c,s=ng.cos(OMEGA*t),ng.sin(OMEGA*t)
    X,Y=x*c+y*s,y*c-x*s
    a,b,d=.01,.03,.01
    H=.06**2-x*x-y*y
    g=((X/a)**2+(Y/b)**2+(z/d)**2-1)*H
    gt=2*OMEGA*X*Y*(a**-2-b**-2)*H
    u=ng.CF((-OMEGA*y+g*g.Diff(y),OMEGA*x-g*g.Diff(x),0))
    ut=ng.CF(((g*gt).Diff(y),-(g*gt).Diff(x),0))
    p=((x/a)**2+(y/b)**2+(z/d)**2-1)*x
    f=ng.CF(tuple(ut[i]+sum(u[j]*u[i].Diff(r)-MU*u[i].Diff(r).Diff(r)
                             for j,r in enumerate((x,y,z)))+p.Diff(axis)
                  for i,axis in enumerate((x,y,z))))
    return u,p,f


def terminal_errors(order):
    def integral(f, i):
        return ng.Integrate(f, mesh, definedon=mesh.Materials(materials[i]), order=order)
    gu = ng.CF(tuple(ue[i].Diff(x) for i in range(3) for x in (ng.x, ng.y, ng.z)), dims=(3,3))
    dp = [sol.components[i+2]-pe for i in range(2)]
    mean = sum(integral(dp[i],i) for i in range(2)) / sum(integral(1,i) for i in range(2))
    e2 = 0.
    for i in range(2):
        dv = sol.components[i]-ue
        dg = ng.grad(sol.components[i])-gu
        e2 += integral(ng.InnerProduct(dv,dv)+ng.InnerProduct(dg,dg), i)
    return dict(u_H1=float(np.sqrt(e2)), p_L2=float(np.sqrt(sum(integral((dp[i]-mean)**2,i) for i in range(2)))))


args.directory.mkdir(parents=True, exist_ok=True)
ng.SetNumThreads(configured_threads())
meshfile = Path('meshes') / f'L{args.level}.vol'
mesh = ng.Mesh(str(meshfile))
mesh_hash = hashlib.sha256(meshfile.read_bytes()).hexdigest()
out = args.directory / f'L{args.level}_N{args.steps}'
out.mkdir(exist_ok=True)
lock = (out/'run.lock').open('a')
# If a parallel worker owns this refinement, wait and reuse its completed result.
fcntl.flock(lock, fcntl.LOCK_EX)
dt = T/args.steps
materials = ['mat_int','mat_ext']

vspaces = [ng.Compress(ng.VectorH1(mesh, order=2, definedon=m, dirichlet=b)) for m,b in zip(materials,bcs)]
pspaces = [ng.Compress(ng.H1(mesh, order=1, definedon=m)) for m in materials]
V, P, C = vspaces[0]*vspaces[1], pspaces[0]*pspaces[1], ng.NumberSpace(mesh)
fes = V*P*C
U, sol, lift = ng.GridFunction(V), ng.GridFunction(fes), ng.GridFunction(fes)
geometry=QuadraticGeometry(mesh)
w=geometry.w
hV=(geometry.volume/mesh.ne)**(1/3)
t = ng.Parameter(0)
ue, pe, forcing = exact_fields(t)
# Evaluate shared subexpressions once per quadrature batch. The time Parameter
# and the deformed physical coordinates are still evaluated at the current step.
forcing = forcing.Compile()
wall_dofs=np.array(list(vspaces[0].GetDofs(mesh.Boundaries("RO"))),dtype=bool)
assert wall_dofs.any()
rigid_lift=ng.GridFunction(vspaces[0])
def trace_data():
    rigid_lift.Interpolate(ng.CF((-OMEGA*ng.y,OMEGA*ng.x,0)),definedon=mesh.Boundaries('RO'))
    if kind=='cylinder': lift.components[0].Interpolate(ue,definedon=mesh.Boundaries('IDISC'))
    lift.components[0].vec.FV().NumPy()[wall_dofs]=rigid_lift.vec.FV().NumPy()[wall_dofs]
    lift.components[1].Interpolate(ue,definedon=mesh.Boundaries('CY|ODISC'))
trace_data()
for label,i in (("RO",0),("IDISC",0),("CY",1),("ODISC",1)):
    if label=='IDISC' and kind!='cylinder': continue
    idx=np.array(list(vspaces[i].GetDofs(mesh.Boundaries(label))),dtype=bool)
    assert np.linalg.norm(lift.components[i].vec.FV().NumPy()[idx])>0,label
for i,part in enumerate(U.components):
    part.Interpolate(ue,definedon=mesh.Materials(materials[i]))
    fixed=~np.array(list(vspaces[i].FreeDofs()),dtype=bool)
    part.vec.FV().NumPy()[fixed]=lift.components[i].vec.FV().NumPy()[fixed]
vol = VolumeForms(fes,V,P,C,U,w,dt,MU,forcing,ng.CF(0),ng.CF(0))
solver = LinearSolverContext(mesh,vspaces,pspaces,dt,MU)
assert solver.mode == 'upper-amg' and os.environ['FSI_UPPER_FALLBACK'] == '0'
surface=Surface(mesh,V,P,geometry)
meta = dict(geometry=kind+'-P2',radius=RADIUS,height=HEIGHT,alpha=0,omega=OMEGA,mu=MU,
            hV=hV,level=args.level,jacobian_lower=geometry.lower,threads=configured_threads(),
            dt=dt,T=T,ndof=fes.ndof,elements=mesh.ne,mesh_sha256=mesh_hash)
if (out/'mesh.json').exists():
    assert all(k=="threads" or meta[k]==v for k,v in json.loads((out/"mesh.json").read_text()).items())
if (out/'result.json').exists():
    result = json.loads((out/'result.json').read_text())
    assert result['status']=='complete' and result['steps']==args.steps
    assert np.load(out/'final.npy',mmap_mode='r').size==fes.ndof
    sys.exit(0)
publish(out/'mesh.json',meta)
print(meta,flush=True)
history = []
start = 0
if (out/'checkpoint.npz').exists():
    with np.load(out/'checkpoint.npz') as data:
        assert str(data['mesh_hash'])==mesh_hash
        start = int(data['step'])
        U.vec.FV().NumPy()[:] = data['u']
    history = json.loads((out/'history.json').read_text())[:start]
    assert len(history)==start


def set_angle(angle):
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    geometry.place(rot,[0,0,OMEGA])
    return rot


with ng.TaskManager():
    for f in (vol.mass,vol.mean_column,vol.mean_row):
        f.Assemble()
    set_angle(OMEGA*start*dt)
    for step in range(start+1,min(args.stop_after or args.steps,args.steps)+1):
        wall = perf_counter()
        vol.old_rhs.Assemble()
        t.Set(step*dt)
        rot = set_angle(OMEGA*step*dt)
        matrix, area_error=surface.assemble(rot,U.vec.FV().NumPy(),MU,hV,fes.ndof,configured_threads())
        for f in (vol.momentum,vol.gradient,vol.divergence,vol.source_rhs):
            f.Assemble()
        forms = (vol.mass,vol.momentum,vol.gradient,vol.divergence,vol.mean_column,vol.mean_row)
        K = combine_interface_and_bulk(matrix,[f.mat for f in forms],offsets=vol.offsets)
        trace_data()
        rhs = ng.BaseVector(vol.old_rhs.vec+vol.source_rhs.vec-K*lift.vec)
        solve_start = perf_counter()
        sol.vec.FV().NumPy()[:] = solver.solve(K,rhs.FV().NumPy(),fes.FreeDofs())+lift.vec.FV().NumPy()
        solve_seconds = perf_counter()-solve_start
        st = solver.stats[-1]
        assert st['relative_residual']<1e-10 and not st.get('fallback',False)
        U.vec.FV().NumPy()[:] = sol.vec.FV().NumPy()[:V.ndof]
        row = dict(step=step,t=step*dt,iterations=st['iterations'],relative_residual=st['relative_residual'],
                   interface_seconds=matrix.fsi_assembly_stats["interface_seconds"],area_relative_error=float(area_error),seconds=perf_counter()-wall)
        row.update(solve_seconds=solve_seconds)
        history.append(row)
        publish(out/'history.json',history)
        if step < args.steps and (step%(2 if args.level==4 else 10)==0 or step in (1,args.stop_after)):
            np.savez(out/'next.npz',step=step,u=U.vec.FV().NumPy(),mesh_hash=mesh_hash)
            (out/'next.npz').replace(out/'checkpoint.npz')
        print(row,flush=True)
        if step==args.steps:
            e12,e16=terminal_errors(12),terminal_errors(16)
            assert all(np.isfinite(v) and v>0 and abs(e12[k]/v-1)<1e-6 for k,v in e16.items())
            np.save(out/'final.npy',sol.vec.FV().NumPy())
            publish(out/'result.json',dict(status='complete',steps=step,T=T,theta=OMEGA*T,errors=e16,order12=e12))
