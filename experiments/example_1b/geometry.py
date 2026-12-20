import ngsolve as ng
from itertools import combinations
from functools import partial
import numpy as np
from isoparametric import QuadraticGeometry as _Geometry


def edge_offsets(mesh, xyz):
    offsets = {}
    for face in mesh.Elements(ng.BND):
        vertices = [v.nr for v in face.vertices]
        z = xyz[vertices, 2]
        if face.mat == 'wall' and np.ptp(z) < 1e-9 and abs(abs(z[0])-np.sqrt(3)) < 1e-8:
            continue
        for i, j in combinations(sorted(vertices), 2):
            if (i,j) in offsets:
                continue
            midpoint = (xyz[i]+xyz[j])/2
            if face.mat in ('slide_i','slide_o'):
                target = 1.5*midpoint/np.linalg.norm(midpoint)
            elif face.mat == 'body':
                target = midpoint/np.linalg.norm(midpoint/[1., .75, .5])
            elif face.mat == 'wall':
                target = midpoint.copy()
                target[:2] *= 2/np.linalg.norm(midpoint[:2])
            else:
                raise ValueError(face.mat)
            offsets[i,j] = target-midpoint
    return offsets


QuadraticGeometry = partial(_Geometry, edge_offsets=edge_offsets, initial_omega=[1,0,1])
