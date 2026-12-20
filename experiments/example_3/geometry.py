import ngsolve as ng
from config import radius
from itertools import combinations
from functools import partial
import numpy as np
from isoparametric import QuadraticGeometry as _Geometry


def edge_offsets(mesh, xyz):
    offsets = {}
    for face in mesh.Elements(ng.BND):
        vertices = [v.nr for v in face.vertices]
        if face.mat in ('body','wall'):
            continue
        for i, j in combinations(sorted(vertices), 2):
            if (i,j) in offsets:
                continue
            midpoint = (xyz[i]+xyz[j])/2
            if face.mat in ('slide_i','slide_o'):
                target=radius*midpoint/np.linalg.norm(midpoint)
            else:
                raise ValueError(face.mat)
            offsets[i,j]=target-midpoint
    return offsets


QuadraticGeometry = partial(_Geometry, edge_offsets=edge_offsets, initial_omega=[0,0,np.pi])
