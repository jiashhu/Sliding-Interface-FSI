"""Common quadrature for radially lifted cylinder sides and optional flat caps.

Axis z, centered at x=y=0. The caps are ordered bottom then top. Face numbering
is lateral faces, bottom faces, top faces on each side independently.
"""
from dataclasses import dataclass
from functools import lru_cache
import os
from time import perf_counter
import numpy as np
from numpy.polynomial.legendre import leggauss

from spherical_overlay import OverlayQuadrature


@dataclass(frozen=True)
class CylinderQuadrature(OverlayQuadrature):
    normals: np.ndarray


@lru_cache(maxsize=12)
def _gauss(order):
    if int(order) != order or order < 1:
        raise ValueError('Expected a positive Gauss order')
    return leggauss(int(order))


def _nodes(a, b, order):
    x, w = _gauss(order)
    return (a+b)/2 + (b-a)/2*x, (b-a)/2*w


def _unique(values, tolerance):
    result = []
    for value in sorted(values):
        if not result or value-result[-1] > tolerance:
            result.append(value)
    return result


def _angles(v):
    a = np.arctan2(v[:, 1], v[:, 0])
    return a[0] + (a-a[0]+np.pi) % (2*np.pi)-np.pi


def _side_bounds(faces):
    raw = np.arctan2(faces[:, :, 1], faces[:, :, 0])
    origin = raw[:, :1]
    angles = origin + (raw-origin+np.pi) % (2*np.pi)-np.pi
    lo = np.c_[angles.min(axis=1), faces[:, :, 2].min(axis=1)]
    hi = np.c_[angles.max(axis=1), faces[:, :, 2].max(axis=1)]
    if np.any(hi[:, 0]-lo[:, 0] >= np.pi/2):
        raise ValueError('Lateral face is too wide for a regular radial lift')
    if np.any(hi[:, 0]-lo[:, 0] <= 1e-14) or np.any(hi[:, 1] <= lo[:, 1]):
        raise ValueError('Degenerate lateral face')
    return angles, lo, hi


class _Boxes:
    """Axis sweep for candidate filtering, then intersection along both axes."""
    def __init__(self, lower, upper):
        self.order = np.argsort(lower[:, 0], kind='stable')
        self.lower = lower
        self.upper = upper
        self.sorted_lower = lower[self.order, 0]
        self.prefix_upper = np.maximum.accumulate(upper[self.order, 0])

    def query(self, lower, upper):
        stop = np.searchsorted(self.sorted_lower, upper[0])
        start = np.searchsorted(self.prefix_upper, lower[0], side='right')
        ids = self.order[start:stop]
        return ids[np.all(self.upper[ids]>lower, axis=1) & (self.lower[ids, 1]<upper[1])]


def _z_edges(tri, angles, middle, base):
    """Represent the two active z endpoints as ratios of affine functions of tan."""
    co, si = np.cos(base), np.sin(base)
    x = tri[:, 0]*co+tri[:, 1]*si
    y = -tri[:, 0]*si+tri[:, 1]*co
    z = tri[:, 2]
    edges = []
    t = np.tan(middle-base)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        if min(angles[i], angles[j]) < middle < max(angles[i], angles[j]):
            fi, fj = np.array([y[i], -x[i]]), np.array([y[j], -x[j]])
            edges.append((fi*z[j]-fj*z[i], fi-fj))
    if len(edges)!=2:
        raise ValueError('Cannot find both endpoints of a lifted lateral face')
    return sorted(edges, key=lambda edge: _rational(edge, t))


def _rational(edge, t):
    n, d = edge
    return (n[0]+n[1]*t)/(d[0]+d[1]*t)


def _crossings(a, b, left, right, base):
    n, d = a
    m, e = b
    polynomial = np.convolve(n, e)-np.convolve(m, d)
    scale = max(np.abs(np.convolve(n, e)).max(), np.abs(np.convolve(m, d)).max())
    if np.max(np.abs(polynomial))<=64*np.finfo(float).eps*scale:
        return []
    degree = np.flatnonzero(np.abs(polynomial)>8*np.finfo(float).eps*scale)[-1]
    roots = np.roots(polynomial[:degree+1][::-1])
    return [base+np.arctan(root.real) for root in roots
            if abs(root.imag)<1e-12 and left<base+np.arctan(root.real)<right]


def _side_patch(inner, outer, ai, ao, left, right, order, radius):
    points, weights = [], []
    base = (left+right)/2
    breaks = _unique([left, right]+[x for x in [*ai, *ao] if left<x<right], 2e-14)
    xi, wi = _gauss(order)
    for a, b in zip(breaks, breaks[1:]):
        middle = (a+b)/2
        li, ui = _z_edges(inner, ai, middle, base)
        lo, uo = _z_edges(outer, ao, middle, base)
        cuts = _unique([a, b]+sum((_crossings(e, f, a, b, base)
                        for e in (li, ui) for f in (lo, uo)), []), 2e-14)
        for c, d in zip(cuts, cuts[1:]):
            theta, wt = _nodes(c, d, order)
            t = np.tan(theta-base)
            low = np.maximum(_rational(li, t), _rational(lo, t))
            high = np.minimum(_rational(ui, t), _rational(uo, t))
            valid = high>low
            if not np.any(valid):
                continue
            z = ((high+low)[:, None]+(high-low)[:, None]*xi)/2
            x = np.broadcast_to((radius*np.cos(theta))[:, None], z.shape)
            y = np.broadcast_to((radius*np.sin(theta))[:, None], z.shape)
            points.append(np.stack((x, y, z), axis=2)[valid].reshape(-1, 3))
            weights.append((radius*wt[:, None]*(high-low)[:, None]/2*wi)[valid].ravel())
    return np.concatenate(points) if points else np.empty((0, 3)), np.concatenate(weights) if weights else np.empty(0)


def _halfplane_clip(poly, normal, offset):
    """Keep normal·point <= offset."""
    if not len(poly):
        return poly
    values = poly @ normal-offset
    result = []
    for i, end in enumerate(poly):
        start, a, b = poly[i-1], values[i-1], values[i]
        if (a<=0)!=(b<=0):
            result.append(start+a/(a-b)*(end-start))
        if b<=0:
            result.append(end)
    return np.array(result).reshape(-1, 2)


def _cap_cells(faces, radius):
    """Triangular interiors plus disjoint circular segments at boundary chords."""
    triangles = np.asarray(faces, dtype=float)/radius
    if np.max(np.linalg.norm(triangles, axis=2))>1+1e-10:
        raise ValueError('Cap vertices must lie in the closed disk')
    cells, edges = [], {}
    for owner, tri in enumerate(triangles):
        area2 = np.linalg.det(np.stack((tri[1]-tri[0], tri[2]-tri[0])))
        if abs(area2)<1e-15:
            raise ValueError('Degenerate flat-cap triangle')
        if area2<0:
            tri = tri[::-1]
        dirs = np.roll(tri, -1, axis=0)-tri
        normals = dirs[:, [1, 0]]*np.array([1, -1])
        offsets = np.einsum('ij,ij->i', normals, tri)
        cells.append((owner, normals, offsets, tri.min(axis=0), tri.max(axis=0)))
        for i, a in enumerate(tri):
            b = tri[(i+1)%3]
            key = tuple(sorted((tuple(a), tuple(b))))
            edges.setdefault(key, []).append((owner, a, b, normals[i], offsets[i]))
    axes = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    for owners in edges.values():
        if len(owners)==2:
            continue
        if len(owners)!=1:
            raise ValueError('Nonmanifold cap edge')
        owner, a, b, n, d = owners[0]
        if not np.allclose(np.linalg.norm([a, b], axis=1), 1, rtol=0, atol=1e-10) or d<=0:
            raise ValueError('Boundary of each cap must be fitted to the same circle')
        extrema = np.vstack([a, b, axes[axes@n>=d]])
        cells.append((owner, -n[None, :], np.array([-d]), extrema.min(axis=0), extrema.max(axis=0)))
    return cells


def _disk_rule(polygon, order):
    """Gauss quadrature of a convex polygon intersected with the unit disk."""
    if len(polygon)<3:
        return np.empty((0, 2)), np.empty(0)
    cuts = list(np.clip(polygon[:, 0], -1, 1))
    next_vertex = np.roll(polygon, -1, axis=0)
    for a, b in zip(polygon, next_vertex):
        edge = b-a
        A, B, C = edge@edge, 2*(a@edge), a@a-1
        discriminant = B*B-4*A*C
        if A>0 and discriminant>=0:
            roots = (-B+np.array([-1, 1])*np.sqrt(discriminant))/(2*A)
            cuts.extend(np.clip(a[0]+roots[(roots>0)&(roots<1)]*edge[0], -1, 1))
    cuts = _unique(cuts, 3e-14)
    points, weights = [], []
    eta, wy = _gauss(order)
    for a, b in zip(cuts, cuts[1:]):
        mid = (a+b)/2
        linear = []
        for p, q in zip(polygon, next_vertex):
            if min(p[0], q[0])<mid<max(p[0], q[0]):
                linear.append((p, (q[1]-p[1])/(q[0]-p[0])))
        if len(linear)<2:
            continue
        phi, wx = _nodes(np.arcsin(a), np.arcsin(b), order)
        x, z = np.sin(phi), np.cos(phi)
        limits = np.stack([p[1]+s*(x-p[0]) for p, s in linear])
        low = np.maximum(limits.min(axis=0), -z)
        high = np.minimum(limits.max(axis=0), z)
        valid = high>low
        y = ((high+low)[:, None]+(high-low)[:, None]*eta)/2
        points.append(np.stack((np.broadcast_to(x[:, None], y.shape), y), axis=2)[valid].reshape(-1, 2))
        weights.append((wx[:, None]*z[:, None]*(high-low)[:, None]/2*wy)[valid].ravel())
    return np.concatenate(points) if points else np.empty((0, 2)), np.concatenate(weights) if weights else np.empty(0)


class CylinderOverlay:
    """Exact surfaces with positive quadrature and separate ownership of both caps."""

    def __init__(self, outer_side, radius, z_bounds, outer_caps=None, order=8):
        self.radius = float(radius)
        self.zmin, self.zmax = map(float, z_bounds)
        if not np.all(np.isfinite((self.radius, self.zmin, self.zmax))) or radius<=0 or self.zmin>=self.zmax:
            raise ValueError('Expected a finite positive cylinder radius and height')
        self.order = order
        _gauss(order)
        self.outer = self._faces(outer_side)
        ao, lo, hi = _side_bounds(self.outer)
        # Unwrapping is local to each face. Two copies on either side cover
        # even triangles whose first vertex is next to the periodic seam.
        shifts = 2*np.pi*np.arange(-2, 3)
        self.side_boxes = _Boxes(np.concatenate([lo+[s, 0] for s in shifts]),
                                 np.concatenate([hi+[s, 0] for s in shifts]))
        self.outer_angles = np.concatenate([ao+s for s in shifts])
        self.outer_caps = self._caps(outer_caps)
        self._native_outer_caps = [None] * len(self.outer_caps)
        self.cap_boxes = [_Boxes(np.array([c[3] for c in cells]), np.array([c[4] for c in cells]))
                          for cells, _ in self.outer_caps]

    @staticmethod
    def _faces(faces):
        a = np.asarray(faces, dtype=float)
        if a.ndim!=3 or a.shape[1:]!=(3, 3) or not len(a) or not np.all(np.isfinite(a)):
            raise ValueError('Expected finite nonempty triangle coordinates of shape (n,3,3)')
        return a

    def _caps(self, caps):
        if caps is None:
            return []
        if len(caps)!=2:
            raise ValueError('Pass both caps in bottom-to-top order')
        result = []
        for faces, z in zip(caps, (self.zmin, self.zmax)):
            faces = self._faces(faces)
            if not np.allclose(faces[:, :, 2], z, rtol=0, atol=1e-10*self.radius):
                raise ValueError('Flat cap faces must lie in the specified end plane')
            result.append((_cap_cells(faces[:, :, :2], self.radius), len(faces)))
        return result

    def quadrature(self, inner_side, inner_caps=None, *, threads=None, backend=None):
        inner = self._faces(inner_side)
        start = perf_counter()
        caps = self._caps(inner_caps)
        self.cap_preparation_seconds = perf_counter()-start
        self.cap_overlay_seconds = []
        if len(caps)!=len(self.outer_caps):
            raise ValueError('Both meshes must agree on whether the end caps are artificial interfaces')
        for side in (inner, self.outer):
            if np.any(np.linalg.norm(side[:, :, :2], axis=2)<=0):
                raise ValueError('Lateral faces must avoid the cylinder axis')
            if np.min(side[:, :, 2])<self.zmin-1e-10*self.radius or np.max(side[:, :, 2])>self.zmax+1e-10*self.radius:
                raise ValueError('Lateral face outside the end planes')
        ai, lo, hi = _side_bounds(inner)
        points, weights, ni, no, ns, counts = [], [], [], [], [], [0]

        def add(xyz, w, i, j, normal):
            if len(w):
                points.append(xyz)
                weights.append(w)
                ni.append(np.full(len(w), i, dtype=np.int64))
                no.append(np.full(len(w), j, dtype=np.int64))
                ns.append(normal)
                counts.append(counts[-1]+len(w))

        from native_interface_legacy import available
        backend = backend or os.environ.get('FSI_CYLINDER_OVERLAY', 'auto')
        if backend not in ('auto', 'native', 'python'):
            raise ValueError('Unknown cylinder overlay backend: '+backend)
        use_native = backend == 'native' or (backend == 'auto' and available())
        if use_native:
            from native_overlay import cylinder_side
            threads = int(os.environ.get('FSI_NATIVE_THREADS', '2')) if threads is None else threads
            if isinstance(threads, bool) or int(threads) != threads or threads < 1:
                raise ValueError('threads must be a positive integer')
            side = cylinder_side(self, inner, ai, lo, hi, _gauss(self.order), int(threads))
            normals = side.points/self.radius
            normals[:, 2] = 0.
            if not caps:
                self._check_side_area(side.weights.sum())
                return CylinderQuadrature(side.points, side.weights, side.inner_faces,
                    side.outer_faces, side.patch_offsets, normals)
            points.append(side.points)
            weights.append(side.weights)
            ni.append(side.inner_faces)
            no.append(side.outer_faces)
            ns.append(normals)
            counts = side.patch_offsets.tolist()
        else:
            for i, tri in enumerate(inner):
                for candidate in self.side_boxes.query(lo[i], hi[i]):
                    j = candidate % len(self.outer)
                    ao = self.outer_angles[candidate]
                    left, right = max(ai[i].min(), ao.min()), min(ai[i].max(), ao.max())
                    xyz, w = _side_patch(tri, self.outer[j], ai[i], ao, left, right, self.order, self.radius)
                    n = xyz/self.radius
                    n[:, 2] = 0
                    add(xyz, w, i, j, n)
        area = sum(w.sum() for w in weights)
        self._check_side_area(area)
        ni0, no0 = len(inner), len(self.outer)
        box = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        for k, ((ic, size_i), (oc, size_o), index) in enumerate(zip(caps, self.outer_caps, self.cap_boxes)):
            z, sign = (self.zmin, -1) if k==0 else (self.zmax, 1)
            cap_start = len(weights)
            cap_clock = perf_counter()
            if use_native:
                from native_overlay import cylinder_cap, pack_cap_cells
                if self._native_outer_caps[k] is None:
                    self._native_outer_caps[k] = pack_cap_cells(oc)
                cap = cylinder_cap(ic, self._native_outer_caps[k], index, _gauss(self.order),
                                   self.radius, z, int(threads))
                points.append(cap.points)
                weights.append(cap.weights)
                ni.append(cap.inner_faces + ni0)
                no.append(cap.outer_faces + no0)
                ns.append(np.broadcast_to([0., 0., sign], cap.points.shape))
                counts.extend((counts[-1]+cap.patch_offsets[1:]).tolist())
            else:
                for i, normals, offsets, lower, upper in ic:
                    for m in index.query(lower, upper):
                        j, other_n, other_d, _, _ = oc[m]
                        polygon = box
                        for n, d in zip(np.vstack((normals, other_n)), np.r_[offsets, other_d]):
                            polygon = _halfplane_clip(polygon, n, d)
                        xy, w = _disk_rule(polygon, self.order)
                        xyz = np.c_[self.radius*xy, np.full(len(w), z)]
                        normal = np.broadcast_to([0., 0., sign], xyz.shape)
                        add(xyz, self.radius**2*w, ni0+i, no0+j, normal)
            self.cap_overlay_seconds.append(perf_counter()-cap_clock)
            area = sum(w.sum() for w in weights[cap_start:])
            area_exact = np.pi*self.radius**2
            if not np.isclose(area, area_exact, rtol=5e-8, atol=0):
                raise ValueError(f'Cap {k} overlay missed or duplicated area: {area} versus {area_exact}')
            ni0, no0 = ni0+size_i, no0+size_o
        return CylinderQuadrature(np.concatenate(points), np.concatenate(weights), np.concatenate(ni),
                                  np.concatenate(no), np.asarray(counts), np.concatenate(ns))

    def _check_side_area(self, area):
        area_exact = 2*np.pi*self.radius*(self.zmax-self.zmin)
        if not np.isclose(area, area_exact, rtol=5e-8, atol=0):
            raise ValueError(f'Lateral overlay missed or duplicated area: {area} versus {area_exact}')
