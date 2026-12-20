from config import sphere,embedded,radius,labels
from netgen.csg import Sphere
from pathlib import Path
import sys, json
import ngsolve as ng
import numpy as np
import netgen.meshing as nm
from netgen.csg import CSGeometry, Ellipsoid, Cylinder, Plane, Pnt, Vec
from geometry import QuadraticGeometry

def mother(h,curvature):
    O=Pnt(0,0,0)
    domains=[]
    for mat,side,cap in [('mat_int','slide_i','IDISC'),('mat_ext','slide_o','ODISC')]:
        icyl=Cylinder(O,Pnt(0,0,1),3.7).bc(side)
        suffix=side[-1]
        if sphere:
            icyl=Sphere(O,3.5).bc(side)
        if embedded:
            icyl=icyl*Plane(Pnt(0,0,2.5),Vec(0,0,1)).bc('top_'+suffix)*Plane(Pnt(0,0,-2.5),Vec(0,0,-1)).bc('bot_'+suffix)
        if mat=='mat_int':
            shape=icyl-Ellipsoid(O,Vec(1,0,0),Vec(0,3,0),Vec(0,0,1)).bc('RO')
        else:
            shape=Cylinder(O,Pnt(0,0,1),6).bc('CY')-icyl
        geo=CSGeometry()
        geo.Add(shape*Plane(Pnt(0,0,4),Vec(0,0,1)).bc(cap)*Plane(Pnt(0,0,-4),Vec(0,0,-1)).bc(cap))
        if mat=="mat_int":
            for sign in (-1,1):
                geo.RestrictH(Pnt(0,sign*3,0),float(sys.argv[4]))
        if sphere and mat=='mat_ext' and len(sys.argv)>5:
            for sign in (-1,1):
                geo.RestrictH(Pnt(0,0,sign*3.5),float(sys.argv[5]))
        mesh=geo.GenerateMesh(maxh=h,curvaturesafety=curvature)
        domains.append((geo,mesh,mat,side))
    return domains
def save(domains,path):
    m=nm.Mesh(dim=3)
    for geo,mesh,material,side in domains:
        sub=ng.Mesh(mesh)
        points=[m.Add(nm.MeshPoint(nm.Pnt(*(np.array(v.point)*.01)))) for v in sub.vertices]
        region=m.AddRegion(material,dim=3)
        for el in sub.Elements(ng.VOL):
            m.Add(nm.Element3D(region,[points[v.nr] for v in el.vertices]))
        labels={k:m.AddRegion(k,dim=2) for k in sorted(set(sub.GetBoundaries()))}
        for el in sub.Elements(ng.BND):
            m.Add(nm.Element2D(labels[el.mat],[points[v.nr] for v in el.vertices]))
    m.Save(str(path))

def build(size,curvature,maxlevel):
    domains=mother(size,curvature)
    Path('meshes').mkdir(exist_ok=True)
    for level in range(1,maxlevel+1):
        if level>1:
            for _,m,_,_ in domains: m.Refine()
        path=Path('meshes')/f'L{level}.vol'
        save(domains,path)
        mesh=ng.Mesh(str(path))
        print(level,mesh.ne,mesh.GetBoundaries(),flush=True)
        if level==1: n=mesh.ne
        assert mesh.ne==n*8**(level-1)
        geometry=QuadraticGeometry(mesh)
        assert all(label in mesh.GetBoundaries() for group in labels for label in group)
        for e in mesh.Elements(ng.BND):
            if e.mat.startswith('slide_'):
                assert all(abs(np.linalg.norm(geometry.xyz[v.nr,:(3 if sphere else 2)])-radius)<1.e-10 for v in e.vertices)
        print('Jac min bound',geometry.lower,'volume',geometry.volume,'hV',(geometry.volume/mesh.ne)**(1/3),flush=True)
if __name__=='__main__':
    build(float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]))
