"""Overlay of two radial lifts to the same sphere and gnomonic quadrature.

Implements the manuscript subsection ``Computation of the interfacial
bilinear forms on Gamma_sr``. Triangle edges are minor great-circle arcs.
Face indices in the result refer to the input order, regardless of winding.
Only NumPy and SciPy are required. Importing this module starts no solver.
"""

from dataclasses import dataclass
from functools import lru_cache
import os

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class OverlayQuadrature:
    points: np.ndarray
    weights: np.ndarray
    inner_faces: np.ndarray
    outer_faces: np.ndarray
    patch_offsets: np.ndarray

    @property
    def patch_count(self):
        return len(self.patch_offsets) - 1


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length <= 1e-15) or not np.all(np.isfinite(length)):
        raise ValueError("A spherical direction is zero or non-finite")
    return v / length


def _triangles(vertices):
    t = np.asarray(vertices, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t):
        raise ValueError("Expected nonempty triangle coordinates of shape (N, 3, 3)")
    t = _unit(t).copy()
    determinant = np.einsum("ij,ij->i", np.cross(t[:, 0], t[:, 1]), t[:, 2])
    if np.any(np.abs(determinant) < 1e-14):
        raise ValueError("Degenerate spherical triangle")
    reverse = determinant < 0
    t[reverse] = t[reverse][:, [0, 2, 1]]
    centers = _unit(t.sum(axis=1))
    cos_radius = np.min(np.einsum("nij,nj->ni", t, centers), axis=1)
    if np.any(cos_radius <= 1e-12):
        raise ValueError("Each lifted triangle must lie strictly in its local hemisphere")
    return t, centers, np.arccos(np.clip(cos_radius, -1, 1))


def _deduplicate(vertices, tolerance):
    result = []
    for v in vertices:
        if not result or np.linalg.norm(v - result[-1]) > tolerance:
            result.append(v)
    if len(result) > 1 and np.linalg.norm(result[0] - result[-1]) <= tolerance:
        result.pop()
    return np.asarray(result, dtype=float).reshape(-1, 3)


def spherical_triangle_intersection(first, second, tolerance=2e-13):
    """Return ordered unit vertices of the intersection (empty for zero area).

    Sutherland--Hodgman clipping is performed with oriented great-circle
    halfspaces. Intersecting a chord with a plane through the sphere center,
    then normalizing it, gives the exact minor-arc intersection in arithmetic.
    No longitude seam or polar coordinate singularity is introduced.
    """
    a, _, _ = _triangles(np.asarray(first)[None])
    b, _, _ = _triangles(np.asarray(second)[None])
    return _clip(a[0], b[0], tolerance)


def _clip(first, second, tolerance):
    polygon = first
    for k in range(3):
        normal = _unit(np.cross(second[k], second[(k + 1) % 3]))
        if len(polygon) < 3:
            return np.empty((0, 3))
        distances = polygon @ normal
        distances[np.abs(distances) <= tolerance] = 0.0
        output = []
        start, ds = polygon[-1], distances[-1]
        for end, de in zip(polygon, distances):
            if (ds >= 0) != (de >= 0):
                output.append(_unit(start + ds / (ds - de) * (end - start)))
            if de >= 0:
                output.append(end)
            start, ds = end, de
        polygon = _deduplicate(output, tolerance)
    if len(polygon) < 3:
        return np.empty((0, 3))
    return polygon


@lru_cache(maxsize=16)
def _triangle_rule(order):
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError("quadrature_order must be a positive integer")
    nodes, weights = leggauss(int(order))
    u, v = np.meshgrid((nodes + 1) / 2, (nodes + 1) / 2, indexing="ij")
    wu, wv = np.meshgrid(weights / 2, weights / 2, indexing="ij")
    # Duffy map from the unit square to the reference triangle of area 1/2.
    barycentric = np.stack((1 - u, u * (1 - v), u * v), axis=-1).reshape(-1, 3)
    return barycentric, (wu * wv * u).ravel()


def gnomonic_polygon_quadrature(vertices, radius=1.0, center=None, order=6):
    """Project a convex spherical polygon, integrate in the plane, lift back.

    With m = normalize(sum(a_j/r)), y_j = a_j/(m.a_j), the planar
    polygon lies in m.y=1. Each triangle uses positive Gauss/Duffy weights.
    x_q = center + r*y_q/|y_q|, W_q = r**2*omega_q/|y_q|**3.
    The Jacobian is used as written, with no area renormalization.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        raise ValueError("center must be a finite vector of length 3")
    a = np.asarray(vertices, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Expected polygon vertices of shape (N, 3)")
    if len(a) < 3:
        return np.empty((0, 3)), np.empty(0)
    a = _unit(a - c)
    m = _unit(a.sum(axis=0))
    denominators = a @ m
    if np.any(denominators <= 1e-12):
        raise ValueError("Polygon must lie strictly inside the projection hemisphere")
    planar = a / denominators[:, None]
    barycentric, rule_weights = _triangle_rule(order)
    points, weights = [], []
    # A fan from a polygon vertex triangulates the straight-sided convex polygon.
    for k in range(1, len(planar) - 1):
        triangle = planar[[0, k, k + 1]]
        twice_area = np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
        if twice_area <= 1e-25:
            continue
        y = barycentric @ triangle
        length = np.linalg.norm(y, axis=1)
        points.append(c + radius * y / length[:, None])
        weights.append(radius**2 * twice_area * rule_weights / length**3)
    if not points:
        return np.empty((0, 3)), np.empty(0)
    return np.concatenate(points), np.concatenate(weights)


class SphereOverlay:
    """Cache the stationary mesh and rebuild overlay quadrature after rotation.

    Coordinates must lie on the same exact sphere. Radial normalization only
    removes roundoff, rather than silently accepting a different geometry.
    A spherical-cap search restricts clipping to possible overlapping faces.
    """

    def __init__(self, outer_triangles, radius, center=None, quadrature_order=6,
                 backend=None):
        self.radius = float(radius)
        self.center = np.zeros(3) if center is None else np.asarray(center, dtype=float)
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("radius must be positive and finite")
        if self.center.shape != (3,) or not np.all(np.isfinite(self.center)):
            raise ValueError("center must be a finite vector of length 3")
        _triangle_rule(quadrature_order)
        self.order = quadrature_order
        self.backend = backend or os.environ.get('FSI_OVERLAY_BACKEND', 'auto')
        if self.backend not in ['auto', 'cpp', 'python']:
            raise ValueError('Overlay backend must be auto, cpp, or python')
        self.outer, self.centers, self.radii = self._prepare(outer_triangles)
        self.max_radius = float(self.radii.max())
        self.tree = cKDTree(self.centers)

    def _prepare(self, vertices):
        relative = np.asarray(vertices, dtype=float) - self.center
        if not np.allclose(np.linalg.norm(relative, axis=-1), self.radius,
                           rtol=1e-8, atol=1e-12 * self.radius):
            raise ValueError("Interface vertices must lie on the prescribed sphere")
        return _triangles(relative)

    def quadrature(self, inner_triangles):
        inner, centers, radii = self._prepare(inner_triangles)
        if self.backend != 'python':
            from native_interface import available
            if self.backend == 'cpp' or available():
                from native_overlay import quadrature_native
                return quadrature_native(self, inner, centers, radii, *_triangle_rule(self.order))
        return self._quadrature_python(inner, centers, radii)

    def _quadrature_python(self, inner, centers, radii):
        """Unchanged reference implementation, including its original search."""
        points, weights, inner_faces, outer_faces = [], [], [], []
        offsets = [0]
        tolerance = 2e-13
        for i, (triangle, cap_center, cap_radius) in enumerate(zip(inner, centers, radii)):
            angle = min(np.pi, cap_radius + self.max_radius + 4 * tolerance)
            candidates = self.tree.query_ball_point(cap_center, 2 * np.sin(angle / 2) + tolerance)
            for j in sorted(candidates):
                if cap_center @ self.centers[j] < np.cos(cap_radius + self.radii[j]) - 4 * tolerance:
                    continue
                polygon = _clip(triangle, self.outer[j], tolerance)
                if len(polygon) < 3:
                    continue
                p, w = gnomonic_polygon_quadrature(
                    self.center + self.radius * polygon, self.radius, self.center, self.order)
                if not len(w):
                    continue
                points.append(p)
                weights.append(w)
                inner_faces.append(np.full(len(w), i, dtype=np.int64))
                outer_faces.append(np.full(len(w), j, dtype=np.int64))
                offsets.append(offsets[-1] + len(w))
        if not weights:
            raise ValueError("The two interface triangulations have no positive-area overlap")
        return OverlayQuadrature(np.concatenate(points), np.concatenate(weights),
                                 np.concatenate(inner_faces), np.concatenate(outer_faces),
                                 np.asarray(offsets, dtype=np.int64))
