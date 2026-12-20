"""Run from the ws7 campaign directory following a successful dt003125 trajectory."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
sys.path.insert(0,str(Path.cwd()))
from compare_time import FluidComparison,ng

def load(d,name):
    return json.loads((d/name).read_text())

a,b=Path('dt00625'),Path('dt003125')
out=Path(__file__).resolve().parent
p,q=(load(d,'metadata.json') for d in (a,b))
assert p['source_sha256']==q['source_sha256']
assert {k:v for k,v in p['parameters'].items() if k not in ('dt','phase_steps')}=={k:v for k,v in q['parameters'].items() if k not in ('dt','phase_steps')}
assert q['parameters']['dt']==.003125 and q['parameters']['phase_steps']==[640,640]
for name in ('reference_mesh_sha256.json','runtime_configuration.json'):
    assert load(a,name)==load(b,name),name
status=load(b,'status.json')
history=load(b,'history.json')
assert status['status']=='complete' and status['final_time']==4 and len(history)==1280
for i,r in enumerate(history,1):
    assert r['step']==i and abs(r['time']-i*.003125)<1e-10 and r['phase']==('powered' if i<=640 else 'free')
    assert not r['solver']['fallback'] and r['solver']['relative_residual']<5e-12
ng.SetNumThreads(1)
with np.load(a/'free/field_320.npz') as coarse,np.load(b/'free/field_640.npz') as fine:
    assert all(abs(float(r['time'])-4)<1e-10 for r in (coarse,fine))
    new=FluidComparison(a).errors(coarse,fine)
with (out/'t4_previous.csv').open() as f:
    old={r['quantity']:r for r in csv.DictReader(f)}
fig,ax=plt.subplots(figsize=(7.3,4.8))
fig.subplots_adjust(left=.12,right=.65,top=.88,bottom=.15)
x=np.array([.1,.05,.025,.0125,.00625])
data=[]
for key,label,color,marker in [('u_L2_ALE','Fluid velocity ($L^2$)','#006984','o'),('p_L2_ALE_meanfree','Mean-free pressure ($L^2$)','#a34b1b','s'),('omega_error','Angular velocity','#70539a','D'),('orientation_error_rad','Attitude (rad)','#347348','^')]:
    row=old[key].copy()
    y=[float(row['E_'+str(s)]) for s in x[:-1]]+[float(new[key])]
    assert np.all(np.isfinite(y)) and min(y)>0
    order=np.log2(y[-2]/y[-1])
    data.append(dict(row,E_0_00625=y[-1],order_new=order))
    ax.loglog(x,y,marker=marker,lw=2,ms=6,color=color,label='%s   %.2f'%(label,order))
ax.loglog(x,.025*x/.1,'--',color='.3',label='Slope 1')
ax.set_xticks(x);ax.set_xticklabels(['0.1','0.05','0.025','0.0125','0.00625']);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlim(.12,.005)
ax.set_xlabel('Coarser time step');ax.set_ylabel('Difference between adjacent solutions')
ax.set_title('Fixed-point propeller at $t=4$',loc='left');ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False,title='Quantity and finest order')
ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(which='major',alpha=.18)
for ext in ('pdf','png'):
    fig.savefig(out/('example3_t4_six_levels.'+ext),dpi=210)
with (out/'example3_t4_six_levels.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
print([(r['quantity'],r['order_new']) for r in data],flush=True)
