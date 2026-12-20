"""Integrate adjacent-step terminal differences on the fixed middle mesh."""
import hashlib,json
from pathlib import Path
import ngsolve as ng
import numpy as np
from geometry import QuadraticGeometry

ng.SetNumThreads(2)
file=Path('meshes/L2.vol')
sha=hashlib.sha256(file.read_bytes()).hexdigest()
m=ng.Mesh(str(file))
materials=['mat_int','mat_ext']
from config import bcs as bc
vs=[ng.Compress(ng.VectorH1(m,order=2,definedon=a,dirichlet=b)) for a,b in zip(materials,bc)]
ps=[ng.Compress(ng.H1(m,order=1,definedon=a)) for a in materials]
fes=(vs[0]*vs[1])*(ps[0]*ps[1])*ng.NumberSpace(m)
g=QuadraticGeometry(m)
c,s=np.cos(1.25*np.pi),np.sin(1.25*np.pi)
g.place(np.array([[c,-s,0],[s,c,0],[0,0,1]]),[0,0,np.pi])
d=ng.GridFunction(fes)
def norms(order):
    def integrate(f,i):
        return ng.Integrate(f,m,definedon=m.Materials(materials[i]),order=order)
    mean=sum(integrate(d.components[i+2],i) for i in range(2))/g.volume
    u2=p2=0.
    for i in range(2):
        a,b=d.components[i],d.components[i+2]-mean
        u2+=integrate(ng.InnerProduct(a,a)+ng.InnerProduct(ng.grad(a),ng.grad(a)),i)
        p2+=integrate(b*b,i)
    return dict(u_H1=float(np.sqrt(u2)),p_L2=float(np.sqrt(p2)))
def get(n):
    path=Path(f'results/L2_N{n}')
    if not (path/'result.json').is_file():return None
    a=json.loads((path/'mesh.json').read_text())
    r=json.loads((path/'result.json').read_text())
    assert a['mesh_sha256']==sha and a['dt']==1.25/n and r['status']=='complete' and r['T']==1.25 and r['steps']==n
    return np.load(path/'final.npy')
rows=[]
for n in [125,250,500,1000]:
    a,b=get(n),get(2*n)
    if a is None or b is None:continue
    d.vec.FV().NumPy()[:]=a-b
    e12,e16=norms(12),norms(16)
    assert all(np.isfinite(v) and v>0 and abs(e12[k]/v-1)<1e-6 for k,v in e16.items()),(e12,e16)
    rows.append(dict(N=n,tau=1.25/n,**e16))
print(json.dumps(rows,indent=2))
Path('paired.tmp').write_text(json.dumps(rows,indent=2))
Path('paired.tmp').replace('paired.json')
