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

def terminal(dt):
    folder=Path('dt_'+str(dt))
    params=json.loads((folder/'metadata.json').read_text())['parameters']
    status=json.loads((folder/'status.json').read_text())
    assert status['status']=='complete' and abs(status['final_time']-4)<1.e-10
    n=round(2/dt)
    assert params['phase_steps']==[n,n] and params['dt']==dt
    def load(k):
        with np.load(folder/'free'/f'field_{k:03d}.npz') as f:
            return dict(f)
    last=load(n)
    w=last['omega'].reshape(3)
    prev=load(n-1)['omega'].reshape(3)
    I=last['inertia']
    torque=I@((w-prev)/dt)+np.cross(w,I@prev)
    return params['mesh_sha256'],last,torque

if __name__=='__main__':
    comparison=FluidComparison(Path('dt_0.1'))
    sha,a,t=terminal(0.1)
    for dt in (0.05,0.025,0.0125,0.00625,0.003125):
        key,b,u=terminal(dt)
        assert sha==key
        print(json.dumps(dict(tau=2*dt,torque=float(np.linalg.norm(t-u)),**comparison.errors(a,b))))
        a,t=b,u
