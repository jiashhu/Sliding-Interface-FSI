"""Read saved S3 endpoints only. Perform ALE pullback and norm integrations on ws8."""
import base64, concurrent.futures as cf, json, subprocess, io, tarfile
from pathlib import Path as P
ssh=['ssh','-o','ConnectTimeout=14','-o','BatchMode=yes','-o','ConnectionAttempts=1']
def retrieve(host):
 cmd='cd ~/ellipsoid-global-p2-1211/results_standard_p2_sine && tar czf - '+' '.join('L3_N%d/%s'%(n,k) for n in {'ws6':[8192],'ws7':[1024],'ws8':[2048,4096,16384]}[host] for k in ['result.json','final.npy','checkpoint.npz','rigid_action_version'])
 res=subprocess.run(ssh+[host,cmd],stdout=subprocess.PIPE,timeout=120,check=True)
 with tarfile.open(fileobj=io.BytesIO(res.stdout),mode='r:gz') as a:
  print(host,[(m.name,m.size) for m in a],flush=True)
 return base64.b64encode(res.stdout).decode()
with cf.ThreadPoolExecutor(2) as pool:
 blobs=list(pool.map(retrieve,['ws6','ws7','ws8']))
code="""
from pathlib import Path as P
import base64, io, tarfile, json, hashlib
import ngsolve as ng, numpy as np
from standard_p2.geometry import QuadraticGeometry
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
for blob in blobs:
 with tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)),mode='r:gz') as a:
  for name in a.getnames():
   if not name.endswith('/result.json'):continue
   def get(f):return a.extractfile(name.split('/')[0]+'/'+f).read()
   r=json.loads(get('result.json')); n=r['N']
   assert r['mesh_sha256']==sha and r['T']==.25 and r['geometry']=='standard-P2' and r['penalty']==0 and r['level']==3
   assert get('rigid_action_version').strip()==b'standard-p2-v1'
   sol=np.load(io.BytesIO(get('final.npy')))
   with np.load(io.BytesIO(get('checkpoint.npz'))) as cp:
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
print('DATA_JSON'+json.dumps(out))
"""
command='cd ~/ellipsoid-global-p2-1211 && export PYTHONPATH="$PWD/package:$PWD:$HOME/ex1-embedded-225-20261208/code/package" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 && "$HOME/ex1-ws8-direct-1128/run-python" -'
r=subprocess.run(ssh+['ws8',command],input='blobs='+repr(blobs)+'\n'+code,text=True,stdout=subprocess.PIPE,timeout=150,check=True)
data=json.loads(r.stdout.split('DATA_JSON')[-1].splitlines()[0])
assert data['mesh_sha256']==json.loads(P('../meshes/levels.json').read_text())['3']['mesh_sha256']
print(data)
assert data['diff'][2:]==json.loads(P('BE_S3_time_saved.json').read_text())['diff'] or all(abs(a[k]-b[k])<1e-12 for a,b in zip(data['diff'][2:],json.loads(P('BE_S3_time_saved.json').read_text())['diff']) for k in ('u_H1','p_L2','omega'))
P('BE_S3_four.json').write_text(json.dumps(data,indent=2))
