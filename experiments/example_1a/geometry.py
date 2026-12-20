import ngsolve as ng
from config import sphere
from itertools import combinations
from functools import partial
import numpy as np
from isoparametric import QuadraticGeometry as _Geometry


def edge_offsets(mesh, xyz):
    offsets = {}
    for face in mesh.Elements(ng.BND):
        vertices = [v.nr for v in face.vertices]
        if face.mat in ('IDISC','ODISC','bot_i','top_i','bot_o','top_o'):
            continue
        for i, j in combinations(sorted(vertices), 2):
            if (i,j) in offsets:
                continue
            midpoint = (xyz[i]+xyz[j])/2
            if sphere and face.mat in ('slide_i','slide_o'):
                target=.035*midpoint/np.linalg.norm(midpoint)
            elif face.mat in ('slide_i','slide_o','CY'):
                r=.06 if face.mat=='CY' else .037
                target=midpoint.copy()
                target[:2]*=r/np.linalg.norm(target[:2])
            elif face.mat=='RO':
                D=np.array([1.,1./9.,1.])*1e4
                target=midpoint.copy()
                for _ in range(6):
                    n=D*target
                    target-=(target@n-1)*n/(2*(n@n))
                assert abs(target@(D*target)-1)<1e-10
            else:
                raise ValueError(face.mat)
            offsets[i,j]=target-midpoint
    return offsets


QuadraticGeometry = partial(_Geometry, edge_offsets=edge_offsets, initial_omega=[0,0,np.pi])
