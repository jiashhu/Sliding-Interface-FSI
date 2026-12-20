from config import sphere
"""Standard P2 geometry on the disjoint affine meshes of the cylindrical Example 1."""
from itertools import combinations

import ngsolve as ng
import numpy as np

EDGES = ((3, 0), (3, 1), (3, 2), (0, 1), (0, 2), (1, 2))


class QuadraticGeometry:
    def __init__(self, mesh):
        self.mesh = mesh
        xyz = np.array([v.point for v in mesh.vertices])
        self.xyz = xyz
        self.offset = {}
        for face in mesh.Elements(ng.BND):
            vertices = [v.nr for v in face.vertices]
            if face.mat in ('IDISC','ODISC','bot_i','top_i','bot_o','top_o'):
                continue
            for i, j in combinations(sorted(vertices), 2):
                if (i,j) in self.offset:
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
                self.offset[i,j]=target-midpoint
        self.trace_offsets={}
        scalar = ng.H1(mesh,order=2)
        self.disp = ng.GridFunction(ng.H1(mesh,order=2,dim=3))
        self.base = np.zeros((scalar.ndof,3))
        self.linear = np.zeros_like(self.base)
        for v in mesh.vertices:
            self.linear[scalar.GetDofNrs(v)[0]] = xyz[v.nr]
        for edge in mesh.edges:
            key = tuple(sorted(v.nr for v in edge.vertices))
            if key in self.offset:
                # NGSolve's quadratic edge function is -lambda_i lambda_j / 2.
                self.base[scalar.GetDofNrs(edge)[0]] = -8*self.offset[key]
        self.inner = np.array(list(scalar.GetDofs(mesh.Materials('mat_int'))),dtype=bool)
        self.omega = [ng.Parameter(0.) for _ in range(3)]
        self.w = ng.Cross(ng.CF(tuple(self.omega)), ng.CF((ng.x,ng.y,ng.z)))
        self.place(np.eye(3), [0,0,np.pi])
        self.certify(mesh)

    def place(self, R, omega):
        disp = self.disp.vec.FV().NumPy().reshape(-1,3)
        disp[:] = self.base
        disp[self.inner] = ((self.linear[self.inner]+self.base[self.inner])@R.T
                            -self.linear[self.inner])
        for parameter, val in zip(self.omega,omega):
            parameter.Set(float(val))
        self.mesh.SetDeformation(self.disp)

    def offsets(self, cells):
        zero = np.zeros(3)
        return np.array([[self.offset.get(tuple(sorted((v[i],v[j]))),zero)
                          for i,j in EDGES] for v in cells])

    def coefficients(self, trace, affine, R):
        if trace not in self.trace_offsets: self.trace_offsets[trace]=self.offsets(trace.vertices)
        offsets = self.trace_offsets[trace] @ R.T
        return np.column_stack([affine.reshape(-1,16),offsets.reshape(-1,18)])

    def certify(self, mesh):
        # det(J_quadratic/J_affine) is cubic. Its Bernstein coefficients bound
        # its entire range on each tetrahedron, including faces and vertices.
        from math import factorial
        cells=np.array([[v.nr for v in e.vertices] for e in mesh.Elements(ng.VOL)])
        offsets=self.offsets(cells)
        x=self.xyz[cells]
        affine=np.linalg.inv(np.concatenate([x,np.ones((*x.shape[:2],1))],axis=2))
        indices=[(a,b,c,3-a-b-c) for a in range(4) for b in range(4-a) for c in range(4-a-b)]
        nodes=np.array(indices)/3.
        collocation=np.array([[6*np.prod([v**k/factorial(k) for v,k in zip(node,alpha)])
                               for alpha in indices] for node in nodes])
        values=[]
        for node in nodes:
            J=np.broadcast_to(np.eye(3),(len(x),3,3)).copy()
            for k,(i,j) in enumerate(EDGES):
                grad=4*(node[i]*affine[:,:3,j]+node[j]*affine[:,:3,i])
                J+=offsets[:,k,:,None]*grad[:,None,:]
            values.append(np.linalg.det(J))
        lower=np.linalg.solve(collocation,np.array(values)).min()
        if not lower>0:
            bad=np.argmin(np.linalg.solve(collocation,np.array(values)).min(axis=0))
            raise ValueError(f'Uncertified quadratic tetrahedron: {lower} at {x[bad].mean(axis=0)}')
        # Independently integrate with the live NGSolve transformation.
        # The mean over a tetrahedron of each degree-three Bernstein basis is 1/20.
        volume=np.abs(np.linalg.det(x[:,1:]-x[:,:1]))/6
        expected=volume@np.linalg.solve(collocation,np.array(values)).mean(axis=0)
        actual=ng.Integrate(1,mesh,order=8)
        if abs(expected-actual)>2e-10*expected:
            raise ValueError(f'NGSolve and midpoint map volumes differ: {expected}, {actual}')
        self.volume=float(actual)
        self.lower=float(lower)
