"""Build and measure a size-scaled family anchored to the existing refined L3."""
import csv, hashlib, itertools, json, shutil, sys
from pathlib import Path
import numpy as np
import ngsolve as ng
def audit(path):
    m=ng.Mesh(str(path))
    xyz=np.array([v.point for v in m.vertices])
    face={}
    rows={}
    for k in ('body','slide_i','slide_o'):
        tri=np.array([[v.nr for v in e.vertices] for e in m.Elements(ng.BND) if e.mat==k])
        face[k]=tri
        ed=np.unique(np.sort(tri[:,[(0,1),(1,2),(0,2)]].reshape(-1,2),axis=1),axis=0)
        lengths=np.linalg.norm(xyz[ed[:,0]]-xyz[ed[:,1]],axis=1)
        rows[k+'_faces']=len(tri)
        for stat,val in zip(('median','p90','max'),np.quantile(lengths,[.5,.9,1])):
            rows[k+'_'+stat]=float(val)
    cells=np.array([[v.nr for v in e.vertices] for e in m.Elements(ng.VOL)])
    diameter=np.max([np.linalg.norm(xyz[cells[:,i]]-xyz[cells[:,j]],axis=1) for i,j in itertools.combinations(range(4),2)],axis=0)
    volumes=np.linalg.det(xyz[cells[:,1:]]-xyz[cells[:,:1]])/6
    assert (volumes<0).all() or (volumes>0).all()
    body={tuple(sorted(c)) for c in face['body']}
    heights=[];diam=[]
    ids=np.flatnonzero(np.sum(np.isin(cells,list(set(face['body'].flatten()))),axis=1)>=3)
    for i in ids:
        for f in itertools.combinations(cells[i],3):
            if tuple(sorted(f)) not in body: continue
            a,b,c=xyz[list(f)]
            heights.append(6*abs(volumes[i])/np.linalg.norm(np.cross(b-a,c-a)))
            diam.append(diameter[i])
    assert len(heights)==len(body)
    for name,vals in [('wall_tet_diam',diam),('wall_normal',heights),('all_tet_diam',diameter)]:
        for stat,val in zip(('median','p90','max'),np.quantile(vals,[.5,.9,1])):
            rows[name+'_'+stat]=float(val)
    return dict(ndof=3*(m.nv+m.nedge)+m.nv+4,elements=m.ne,h_vol=(float(sum(abs(volumes)))/m.ne)**(1/3),
                mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**rows)

