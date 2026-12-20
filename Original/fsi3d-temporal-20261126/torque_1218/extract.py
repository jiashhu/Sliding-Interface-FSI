"""Read only rotation data from saved checkpoints on each compute host. No solver."""
import json, hashlib, socket, sys, datetime, os
from pathlib import Path
import numpy as np

host=socket.gethostname().split('.')[0]
base=Path.cwd()
sources={'ws7':{20:'dt1',40:'dt05',320:'dt00625',640:'dt003125'},
         'AMAs3':{80:'/data/home/jiashhu/FSI3D-paper-propeller-20261122/runs/mg_160_pressure1_20261125_01',160:'dt0125'}}
assert host in sources
assert base==Path('/home/jiashhu/fsi3d-temporal-20261126' if host=='ws7' else '/data/home/jiashhu/fsi3d-temporal-20261126')
target=base/'runs/torque_temporal_1218'/sys.argv[1]
assert target.parent==base/'runs/torque_temporal_1218' and not target.exists()
target.mkdir(parents=True,exist_ok=False)
script=src
(target/'extract.py').write_bytes(script)
def sha(data):return hashlib.sha256(data).hexdigest()
def read(f):return json.loads(f.read_text())
def rotate(w,dt):
    t=np.linalg.norm(w)*dt
    x,y,z=w/np.linalg.norm(w)
    skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(t)*skew+(1-np.cos(t))*(skew@skew)
def collect(root,n):
    dt=2/n
    meta=read(root/'metadata.json')
    pars=meta['parameters']
    stat=read(root/'status.json')
    init=read(root/'initial_conditions.json')
    h=read(root/'history.json')
    assert stat['status']=='complete' and abs(stat['final_time']-4)<1e-10
    assert pars['mesh_sha256']=='da0db4500dbe012e2afed09219147a9773532258d32fdd6501731aecc2315830'
    assert pars['dt']==dt and pars['phase_steps']==[n,n]
    assert [pars[k] for k in ['mu','rho_s','rho_f','penalty']]==[.01,10000,1,0]
    assert meta['source_sha256']['EX2/PaperEX2_stage2.py']=='1051a0b8b15fb38d88490504fa8480532b7c440841ee0a0e0b9c8c084be9e0e6'
    assert len(h)==2*n and all(not r['solver']['fallback'] for r in h)
    assert len(list((root/'free').glob('field_*.npz')))==n
    ev=np.linalg.eigvalsh(init['inertia'])
    t_first=None
    trace=[]
    defect=[]
    for j in range(n+1):
        phase='free' if j else 'powered'
        k=j if j else n
        r=h[n+j-1]
        assert r['phase']==phase and r['step']==n+j and r['phase_step']==k
        with np.load(root/phase/('field_%03d.npz'%k),allow_pickle=False) as f:
            w=f['omega'].reshape(3)
            I=f['inertia']
            assert abs(float(f['time'].item())-(2+j*dt))<1.e-10
            assert int(f['phase_step'].item())==k
            assert 'torque' not in f and 'torque' not in r
        wh=np.array([r['omega_'+c] for c in 'xyz'])
        assert abs(r['time']-2-j*dt)<1e-10 and np.max(abs(w-wh))<1e-13
        assert np.max(abs(np.linalg.eigvalsh(I)-ev))<1.e-12
        assert abs(.5*w@I@w-r['rigid_energy'])<1e-12
        if j:
            R=rotate(last_w,dt)
            defect.append(float(np.max(abs(I-R@last_I@R.T))))
            torque=I@((w-last_w)/dt)+np.cross(w,I@last_w)
            assert np.isfinite(torque).all()
            trace.append(torque.tolist())
        else:
            assert np.max(abs(w-np.pi*np.array([1,0,1])))<1e-12
        last_I,last_w=I,w
    assert max(defect)<1e-12
    return dict(folder=str(root),tau=dt,steps=2*n,free_steps=n,
      inputs_sha256=sha((root/'metadata.json').read_bytes()),source=meta['revision'],
      mesh=pars['mesh_sha256'],stage2=meta['source_sha256']['EX2/PaperEX2_stage2.py'],
      max_residual=max(r['solver']['relative_residual'] for r in h),
      max_inertia_update_abs=max(defect),terminal_omega=w.tolist(),terminal_torque=trace[-1]), trace
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
summaries={}
for n,path in sources[host].items():
    summary,trace=collect((base/path).resolve(),n)
    summaries[n]=summary
    (target/('T%d.json'%n)).write_text(json.dumps(trace))
    print(n,summary['terminal_torque'],summary['max_inertia_update_abs'],summary['max_residual'],flush=True)
report=dict(host=host,output=str(target),started=now,python=sys.version,numpy=np.__version__,script_sha256=sha(script),
  command='extract.py '+sys.argv[1],runs=summaries,thread_limit=os.environ.get('OPENBLAS_NUM_THREADS'),status='complete')
(target/'input_summary.json').write_text(json.dumps(report,indent=2))
print(target)
