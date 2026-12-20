"""Temporal differences on the common reference mesh for the rotating propeller."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
import ngsolve as ng
import numpy as np
from rotation import direction_angle

TIMES = (.1, .5, 1., 1.5, 2., 2.1, 2.5, 3., 3.5, 4.)
def read_json(p):
    return json.loads(p.read_text())

def history(folder):
    with (folder/'history.csv').open() as stream:
        return {round(float(r['time']),8):r for r in csv.DictReader(stream)}

def field(folder,row):
    return np.load(folder/row['phase']/('field_%03d.npz'%int(row['phase_step'])))

class FluidComparison:
    def __init__(self,folder):
        ref = folder/'reference_mesh'
        self.mesh = m = ng.Mesh(str(ref/'combined.vol'))
        indices = np.load(ref/'inner_indices.npy')
        self.x = np.array([v.point for v in m.vertices])[indices]
        spaces = []
        for mat,bc in [('mat_int','rotator'),('mat_ext','xmin|xmax|ymin|ymax|zmin|zmax')]:
            spaces.append(ng.Compress(ng.VectorH1(m,order=2,definedon=mat,dirichlet=bc)))
        for mat in ('mat_int','mat_ext'):
            spaces.append(ng.Compress(ng.H1(m,order=1,definedon=mat)))
        self.fields = [ng.GridFunction(s) for s in spaces]
        self.sizes = [s.ndof for s in spaces]
        self.regions = [m.Materials(s) for s in ('mat_int','mat_ext')]
        self.volume = sum(self.integral(1,i) for i in (0,1))
    def integral(self,val,i):
        return ng.Integrate(val,self.mesh,definedon=self.regions[i],order=6)
    def orientation(self,coords):
        left,_,right = np.linalg.svd(self.x.T @ coords)
        rt = left @ right
        if np.linalg.det(rt)<0 or np.max(np.abs(self.x @ rt-coords))>1e-10:
            raise ValueError('Rigid alignment check failed')
        return rt.T
    def errors(self,a,b):
        # Vector components remain in laboratory axes in both ALE pullbacks.
        for z in (a,b):
            if z['solution'].size!=sum(self.sizes)+1:
                raise ValueError('FE layout mismatch')
        delta = a['solution']-b['solution']
        for f,values in zip(self.fields,np.split(delta,np.cumsum(self.sizes))):
            f.vec.FV().NumPy()[:]=values
        u=self.fields[:2]; p=self.fields[2:]
        uerr=sum(self.integral(ng.InnerProduct(v,v),i) for i,v in enumerate(u))
        mean=sum(self.integral(v,i) for i,v in enumerate(p))/self.volume
        perr=sum(self.integral((v-mean)**2,i) for i,v in enumerate(p))
        relative=self.orientation(a['ori_coords']).T @ self.orientation(b['ori_coords'])
        skew=relative-relative.T
        angle=math.atan2(np.linalg.norm(skew)/(2*math.sqrt(2)),(np.trace(relative)-1)/2)
        return dict(u_L2_ALE=math.sqrt(uerr),p_L2_ALE_meanfree=math.sqrt(perr),
                    omega_error=float(np.linalg.norm(a['omega']-b['omega'])),
                    omega_axis_error_deg=direction_angle(a['omega'],b['omega']),
                    orientation_error_rad=angle)
def publish(path, rows):
    with path.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('a',type=Path);ap.add_argument('b',type=Path)
    ap.add_argument('out',type=Path);ap.add_argument('--wait',action='store_true')
    args=ap.parse_args()
    for folder in (args.a,args.b):
        assert (folder/'metadata.json').exists()
    afp,bfp=[read_json(d/'reference_mesh_sha256.json') for d in (args.a,args.b)]
    if afp!=bfp:raise ValueError('Reference mesh identity mismatch')
    ng.SetNumThreads(1)
    fields=FluidComparison(args.a)
    rows=[]
    while True:
        if all((d/'history.csv').is_file() for d in (args.a,args.b)):
            a,b=history(args.a),history(args.b)
            for t in TIMES[len(rows):]:
                if t not in a or t not in b:break
                with field(args.a,a[t]) as x,field(args.b,b[t]) as y:
                    assert abs(float(x['time'])-t)<1e-10 and abs(float(y['time'])-t)<1e-10
                    rows.append(dict(t=t,phase=a[t]['phase'],**fields.errors(x,y)))
                publish(args.out,rows)
            if len(rows)==len(TIMES):
                omega_rows=[]
                for t in sorted(set(a)&set(b)):
                    if t < 2:continue
                    wa,wb=[np.array([float(hist[t]['omega_'+k]) for k in 'xyz']) for hist in (a,b)]
                    omega_rows.append(dict(t=t,omega_error=np.linalg.norm(wa-wb),axis_error_deg=direction_angle(wa,wb)))
                publish(args.out.with_name(args.out.stem+'_omega.csv'),omega_rows)
                return
        states=[read_json(d/'status.json')['status'] for d in (args.a,args.b)]
        if not args.wait:return
        if 'failed' in states or states==['complete','complete']:
            raise RuntimeError('Missing samples: '+repr(states))
        time.sleep(45)
if __name__=='__main__':main()
