"""Compute torque self-differences on identical physical time grids."""
import csv,json,sys,hashlib,socket,numpy as np
from pathlib import Path
assert socket.gethostname().split('.')[0]=='ws7'
def read(p):return json.loads(Path(p).read_text())
here=Path.cwd()
root=here.parent.parent.parent
a=here.parent/'checks-ws7-v1'
s7=read(a/'input_summary.json')
s3,T80_20,T160=read('ws3-sampled.json')
assert s7['script_sha256']==s3['script_sha256']
assert s7['status']==s3['status']=='complete'
levels=s7['runs'].copy()
levels.update(s3['runs'])
ns=sorted(map(int,levels))
assert ns==[20,40,80,160,320,640]
tau=2./np.array(ns[:-1])
out=here/sys.argv[1]
assert out.parent==here
out.mkdir()
(out/'compare.py').write_bytes(src)
def fixed(m):
    rows=[]
    for n in ns:
        if n<m:continue
        if n==80:
            assert m==20
            v=T80_20
        else:
            trace=T160 if n==160 else read(a/('T%d.json'%n))
            assert len(trace)==n
            v=trace[n//m-1::n//m]
        assert len(v)==m and v[-1]==levels[str(n)]['terminal_torque']
        rows.append(v)
    return np.array(rows)
def norm(x):return np.linalg.norm(x,axis=-1)
def diff(x):return norm(x[:-1]-x[1:])
def rates(x):return np.log2(x[:-1]/x[1:])
def fio(fname,rows):
    with (out/fname).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
T=fixed(20)
Tf=fixed(160)
assert np.all(T[-3:]==Tf[:,7::8,:])
w=np.array([levels[str(n)]['terminal_omega'] for n in ns])
old=root/'refine003125/example3_t4_six_levels.csv'
with old.open() as f:
    table=list(csv.DictReader(f))
archive={r['quantity']:[float(r[k]) for k in ('E_0.1','E_0.05','E_0.025','E_0.0125','E_0_00625')] for r in table}
print('source',old,'omega verification',diff(w),np.max(abs(diff(w)-archive['omega_error'])))
np.testing.assert_allclose(diff(w),archive['omega_error'],rtol=1e-10,atol=1e-13)
D20=diff(T)
D160=diff(Tf)
time20=2+np.arange(1,21)/10.
time160=2+np.arange(1,161)/80.
Dfinal=D20[:,-1]
m20=D20.max(axis=1)
m160=D160.max(axis=1)
rms20=np.sqrt(np.mean(D20**2,axis=1))
rms160=np.sqrt(np.mean(D160**2,axis=1))
components=abs(T[:-1,-1]-T[1:,-1])
for name,x in [('terminal',Dfinal),('max20',m20),('rms20',rms20),('max160',m160),('rms160',rms160),('t4_xyz',components)]:
    print(name,x,'order',rates(x))
print('max locations',time20[np.argmax(D20,axis=1)], time160[np.argmax(D160,axis=1)])
print('first, min, mean, final',D160[:,0],D160.min(axis=1),D160.mean(axis=1),D160[:,-1])
print('sampled D20',D20)
print('time order quantiles',np.quantile(np.log2(D160[0]/D160[1]),[0,.1,.5,.9,1]))
rows=[]
for j,dt in enumerate(tau):
    row={'tau':dt,'tau_half':dt/2,'torque_diff_t4':Dfinal[j],'order_t4':rates(Dfinal)[j-1] if j else '',
         'abs_dx':components[j,0],'abs_dy':components[j,1],'abs_dz':components[j,2],
         'max20':m20[j],'t_max20':time20[D20[j].argmax()],'order_max20':rates(m20)[j-1] if j else '',
         'rms20':rms20[j],'order_rms20':rates(rms20)[j-1] if j else '',
         'max160':m160[j-3] if j>=3 else '', 't_max160':time160[D160[j-3].argmax()] if j>=3 else '',
         'order_max160':rates(m160)[0] if j==4 else '','rms160':rms160[j-3] if j>=3 else '',
         'order_rms160':rates(rms160)[0] if j==4 else ''}
    row.update({key:val[j] for key,val in archive.items()})
    rows.append(row)
fio('torque_rates.csv',rows)
fio('terminal_torque.csv',[dict(tau=2./n,Tx=t[0],Ty=t[1],Tz=t[2],magnitude=norm(t)) for n,t in zip(ns,T[:,-1])])
np.savez(out/'summary_arrays.npz',tau=tau,T=T,Tf=Tf,times=time20,times_f=time160,d=D20,df=D160)
info=dict(host='ws7',method='I_new @ (omega_new-omega_old)/dt + cross(omega_new, I_new @ omega_old)',time='2<t<=4',common_nodes='2+j/10, j=1..20 for all; 2+j/80, j=1..160 for finest three',version=hashlib.sha256(src).hexdigest(),omega_max_deviation=float(np.max(abs(diff(w)-archive['omega_error']))),figure_source=str(old),inputs=[s3,s7],status='complete')
(out/'manifest.json').write_text(json.dumps(info,indent=2))
