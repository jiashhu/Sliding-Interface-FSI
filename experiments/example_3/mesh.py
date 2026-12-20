"""Rebuild the example 3 fluid mesh on the original triangulated propeller."""
import json, os, sys, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import ngsolve as ng
import netgen.meshing as nm
from netgen.csg import CSGeometry, Sphere, Pnt, OrthoBrick
from netgen.read_gmsh import ReadGmsh
from pressure_support_mesh import split_boundary_only_cells
from config import radius, case, design_target as target
src=Path(__file__).resolve().parent
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
from config import mesh_h as h
assert .006<h<.025
ng.SetNumThreads(4)
np.random.seed(812)
assert sha(src/'RO2.msh')=='9a8c5c8ac7f0eb3b95cb4baa3859b3153912f8704261c1bfa40f72b673ed1929'
blade=ng.Mesh(ReadGmsh(str(src/'RO2.msh')))
def surface(m,name=None):
    verts=np.array([v.point for v in m.vertices])
    return verts[np.array([[v.nr for v in f.vertices] for f in m.Elements(ng.BND) if not name or f.mat==name])]
def volume_mesh(groups):
    sub=nm.Mesh(dim=3)
    for i,(name,triangles) in enumerate(groups,1):
        fd=sub.Add(nm.FaceDescriptor(bc=i,domin=1,domout=0,surfnr=i))
        sub.SetBCName(i-1,name)
        ids={}
        for tri in triangles:
            face=[]
            for x in tri:
                key=tuple(x)
                if key not in ids: ids[key]=sub.Add(nm.MeshPoint(nm.Pnt(*x)))
                face.append(ids[key])
            sub.Add(nm.Element2D(fd,face))
    sub.GenerateVolumeMesh()
    return ng.Mesh(sub)
def geom(obj):
    c=CSGeometry()
    c.Add(obj)
    return ng.Mesh(c.GenerateMesh(maxh=h))
print('Generating',case,h,radius,flush=True)
solid=surface(blade)
# Integrate second moments on the oriented cones from 0 to each blade facet.
vol=np.linalg.det(solid)/6
assert vol.sum()>0 and np.linalg.norm(solid,axis=2).max()<radius
s=solid.sum(axis=1)
Q=np.einsum('k,kij->ij',vol,(solid.transpose(0,2,1)@solid+s[:,:,None]*s[:,None,:]))/20
I0=10000*(np.trace(Q)*np.eye(3)-Q)
vals=np.linalg.eigvalsh(I0)
print('solid',vol.sum(),vals,flush=True)
assert np.allclose(vals,[.00187335,.00187416,.00317608],rtol=.0001,atol=0)
sphere=surface(geom(Sphere(Pnt(0,0,0),radius)))
box=surface(geom(OrthoBrick(Pnt(-.15,-.15,-.15),Pnt(.15,.15,.15))))
inner=volume_mesh([('slide_i',sphere),('body',solid[:,::-1])])
outer=volume_mesh([('slide_o',sphere[:,::-1]),('wall',box)])
print('affine counts',inner.ne,outer.ne,inner.ne+outer.ne,flush=True)
M=nm.Mesh(dim=3)
repairs=[]
for mat,sub,bc in [('mat_int',inner,'body'),('mat_ext',outer,'wall')]:
    sub,n=split_boundary_only_cells(sub,bc)
    repairs.append(n)
    bulk=M.AddRegion(mat,dim=3)
    ids={k:M.AddRegion(k,dim=2) for k in dict.fromkeys(sub.GetBoundaries())}
    pts=[M.Add(nm.MeshPoint(nm.Pnt(*v.point))) for v in sub.vertices]
    for el in sub.Elements(ng.VOL):
        M.Add(nm.Element3D(bulk,[pts[v.nr] for v in el.vertices]))
    for el in sub.Elements(ng.BND):
        M.Add(nm.Element2D(ids[el.mat],[pts[v.nr] for v in el.vertices]))
mesh=ng.Mesh(M)
counts=Counter(e.mat for e in mesh.Elements(ng.BND))
assert counts['slide_i']==counts['slide_o']==len(sphere) and counts['body']==len(solid) and counts['wall']==len(box)
assert abs(ng.Integrate(1,mesh,order=3)+vol.sum()-.027)<1.e-10
M.Save('reference.vol')
loaded=ng.Mesh('reference.vol')
assert loaded.ne==mesh.ne and Counter(e.mat for e in loaded.Elements(ng.BND))==counts
meta=dict(case=case,h=h,radius=radius,target=target,tetrahedra=mesh.ne,split=repairs,counts=counts,
          blade=sha(src/'RO2.msh'),sha=sha('reference.vol'),density=10000,I0=I0.tolist(),eigenvalues=vals.tolist(),
          ngsolve=ng.__version__,source=sha(__file__),solid_volume=float(vol.sum()))
print(meta,flush=True)
Path('mesh.tmp').write_text(json.dumps(meta,indent=2))
Path('mesh.tmp').replace('mesh.json')
