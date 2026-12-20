
from pathlib import Path as P
import json, hashlib
import ngsolve as ng, numpy as np
from geometry import QuadraticGeometry
ng.SetNumThreads(4)
mesh=P('meshes/L3.vol')
sha=hashlib.sha256(mesh.read_bytes()).hexdigest()
m=ng.Mesh(str(mesh))
mats=['mat_int','mat_ext']
vs=[ng.Compress(ng.VectorH1(m,order=2,definedon=k,dirichlet=bc)) for k,bc in zip(mats,['body','wall'])]
ps=[ng.Compress(ng.H1(m,order=1,definedon=k)) for k in mats]
V,Pd=vs[0]*vs[1],ps[0]*ps[1]
u,p=ng.GridFunction(V),ng.GridFunction(Pd)
g=QuadraticGeometry(m)
states={}
def arr(v):return v.FV().NumPy()
for count in [1024,2048,4096,8192,16384]:
    folder=P(f'results/L3_N{count}')
    def get(name):return (folder/name).read_bytes()
    r=json.loads(get('result.json')); n=r['N']
    assert r['mesh_sha256']==sha and r['T']==.25 and r['geometry']=='standard-P2' and r['penalty']==0 and r['level']==3
    assert get('rigid_action_version').strip()==b'standard-p2-v1'
    sol=np.load(folder/'final.npy')
    with np.load(folder/'checkpoint.npz') as cp:
     assert str(cp['sha'])==sha and cp['step']==n//4 and cp['N']==n
     assert len(sol)==V.ndof+Pd.ndof+1 and np.array_equal(sol[:V.ndof],cp['U'])
     vel=cp['U'].copy(); R=cp['R']; omega=cp['omega']
     assert np.linalg.norm(R.T@R-np.eye(3))<1e-10
     assert abs(np.linalg.norm(omega-np.array([np.cos(.25),np.sin(.25),1]))-r['errors']['omega'])<1e-12
     vel[:vs[0].ndof]=(R.T@vel[:vs[0].ndof].reshape(3,-1)).ravel()
     states[n]=(vel,sol[V.ndof:-1],omega,r['errors'])
def integ(f,i):return ng.Integrate(f,m,definedon=m.Materials(mats[i]),order=10)
diff=[]
for n in [1024,2048,4096,8192]:
 x,y=states[n],states[n*2]
 arr(u.vec)[:]=x[0]-y[0]; arr(p.vec)[:]=x[1]-y[1]
 mean=sum(integ(f,i) for i,f in enumerate(p.components))/g.volume
 p2=sum(integ((f-mean)**2,i) for i,f in enumerate(p.components))
 h1=sum(integ(ng.InnerProduct(f,f)+ng.InnerProduct(ng.grad(f),ng.grad(f)),i) for i,f in enumerate(u.components))
 diff.append(dict(N=n,u_H1=np.sqrt(h1),p_L2=np.sqrt(p2),omega=np.linalg.norm(x[2]-y[2])))
out=dict(mesh_sha256=sha,level=3,T=.25,exact={n:s[3] for n,s in states.items()},diff=diff)
print(json.dumps(out))
