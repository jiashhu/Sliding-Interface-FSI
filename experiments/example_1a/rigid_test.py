"""Rigid rotation patch test on both sides of a nonmatching cylinder."""
import sys
import numpy as np
import ngsolve as ng
from geometry import QuadraticGeometry
from pathlib import Path
import config
from surface import Surface
from trace_mesh import InterfaceTrace
from cylindrical_interface import CappedCylinderAssembly
ng.SetNumThreads(4)
for level in (1,2):
    mesh=ng.Mesh(f'meshes/L{level}.vol')
    mats=['mat_int','mat_ext']
    vi,vo=[ng.Compress(ng.VectorH1(mesh,order=2,definedon=m)) for m in mats]
    pi,po=[ng.Compress(ng.H1(mesh,order=1,definedon=m)) for m in mats]
    V,P=vi*vo,pi*po
    v=ng.GridFunction(V)
    geo=QuadraticGeometry(mesh)
    surface=Surface(mesh,V,P,geo, config, check_coverage=False)
    for theta in (.137,1.25*np.pi):
        c,s=np.cos(theta),np.sin(theta)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        geo.place(R,[0,0,1])
        for part,mat in zip(v.components,mats):
            part.Interpolate(ng.CF((-ng.y,ng.x,0)),definedon=mesh.Materials(mat))
        a=v.vec.FV().NumPy()
        A,area=surface.assemble(R,a,.01,.005,V.ndof+P.ndof,4)
        b=np.r_[a,np.zeros(P.ndof)]
        res=np.linalg.norm(A@b)/(np.linalg.norm(A.data)*np.linalg.norm(b))
        skew=np.linalg.norm((A+A.T).data)/np.linalg.norm(A.data)

        print(level,theta,res,skew,area,flush=True)
        assert max(res,skew)<1e-10 and area<5.e-8
