"""Deterministic sphere meshes shared by geometry and assembly validation."""
import itertools
import numpy as np


def octahedron(refinements=0):
    axes = np.eye(3)
    triangles = np.array([[sx*axes[0], sy*axes[1], sz*axes[2]]
                          for sx, sy, sz in itertools.product([-1, 1], repeat=3)])
    for _ in range(refinements):
        a, b, c = triangles.transpose(1, 0, 2)
        def midpoint(x, y):
            z = x+y
            return z/np.linalg.norm(z, axis=1)[:, None]
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        triangles = np.concatenate([np.stack(t, axis=1) for t in
                                    [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]])
    return triangles


def rotation(angle, axis=(1, 2, 3)):
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    x, y, z = a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.cos(angle)*np.eye(3)+(1-np.cos(angle))*np.outer(a, a)+np.sin(angle)*k
