"""Physical subdomains and common rule, with the Example 1(a) implementation."""
import os, sys, hashlib, json, socket
from pathlib import Path
import ngsolve as ng
import numpy as np
from config import case,inflow,mu,radius,half,outer,bcs
from geometry import QuadraticGeometry
from surface import Surface
from performance import configured_threads
from time import perf_counter

def publish(file,data):
    file=Path(file)
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    tmp.replace(file)

def rotation(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

threads=configured_threads()
host=socket.gethostname().split('.')[0]
assert (host,case) in [('ws7',2),('ws8',4)]
root=Path.home()/'fsi-cyl-be-1217'/'runs'/'cylinder_be_1217'/f'ex{case}-{host}'
assert root==Path.cwd().parent and 1<=threads<=len(os.sched_getaffinity(0))
ng.SetNumThreads(threads)
mf=root/'mesh/reference.vol'
info=json.loads((root/'mesh/mesh.json').read_text())
assert (root/'mesh/completed').exists() and info['case']==case and abs(info['radius']-radius)<1e-12
assert sha(mf)==info['sha']
mesh=ng.Mesh(str(mf))
materials=['mat_int','mat_ext']
vs=[ng.Compress(ng.VectorH1(mesh,order=2,definedon=m,dirichlet=b)) for m,b in zip(materials,bcs)]
ps=[ng.Compress(ng.H1(mesh,order=1,definedon=m)) for m in materials]
V,P=vs[0]*vs[1],ps[0]*ps[1]
C=None if inflow else ng.NumberSpace(mesh)
fes=V*P if inflow else V*P*C
U=ng.GridFunction(V)
print('dofs',fes.ndof,'velocity',V.ndof,'pressure',P.ndof,'NE',mesh.ne,flush=True)
geo=QuadraticGeometry(mesh)
print('geometry lower',geo.lower,'volume',geo.volume,flush=True)
surf=Surface(mesh,V,P,geo)
hV=(geo.volume/mesh.ne)**(1/3)
meta=dict(case=case,host=host,ne=mesh.ne,ndof=fes.ndof,nv=V.ndof,np=P.ndof,threads=threads,
    geometry='quadratic cylinders, original triangulated blades',hV=hV,mesh=info,
    mu=mu,radius=radius,half=half,outer=outer,ngsolve=ng.__version__,alpha=0,rule='cylinder overlay 6x6',
    jacobian_lower=geo.lower,crc=sha(Path(__file__).with_name('surface.py')))
if __name__=='__main__':
    checks=[]
    with ng.TaskManager():
        for angle in [2*np.pi-np.pi/80,0.,2*np.pi+0.001]:
            start=perf_counter()
            rot=rotation(angle)
            geo.place(rot,[0,0,0.])
            A,err=surf.assemble(rot,U.vec.FV().NumPy(),mu,hV,fes.ndof,threads)
            from scipy.sparse.linalg import norm
            skew=norm(A+A.T)/norm(A)
            assert skew<1.e-12 and err<1.e-9
            test=dict(angle=angle,area_relative_error=float(err),skew=float(skew),
                      nodes=surf.nodes,seconds=perf_counter()-start)
            checks.append(test)
            print('overlay',test,flush=True)
            del A
    publish('verified.json',dict(meta=meta,checks=checks))
