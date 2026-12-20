"""Checked ctypes boundary for native spherical clipping and quadrature."""
import ctypes
from functools import lru_cache
import os

import numpy as np
from native_interface import _library


@lru_cache(maxsize=1)
def _geometry_library():
    library = _library()
    create = library.fsi_overlay_create
    create.argtypes = ([ctypes.c_int64] + [ctypes.c_void_p] * 8 +
                       [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_double, ctypes.c_void_p, ctypes.c_double,
                        ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
    create.restype = ctypes.c_int
    library.fsi_overlay_copy.argtypes = [ctypes.c_void_p] * 6
    library.fsi_overlay_copy.restype = ctypes.c_int
    library.fsi_overlay_free.argtypes = [ctypes.c_void_p]
    library.fsi_overlay_free.restype = None
    return library


def quadrature_native(overlay, inner, centers, radii, barycentric, rule_weights,
                      threads=None):
    """Keep cKDTree's compiled search, batch it once, clip/integrate in C++."""
    threads = int(os.environ.get('FSI_NATIVE_THREADS', '2')) if threads is None else threads
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError('threads must be a positive integer')
    tolerance = 2e-13
    angle = np.minimum(np.pi, radii + overlay.max_radius + 4*tolerance)
    candidates = overlay.tree.query_ball_point(
        centers, 2*np.sin(angle/2) + tolerance, return_sorted=True)
    lengths = np.fromiter((len(c) for c in candidates), dtype=np.int64, count=len(inner))
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths)))
    indices = np.concatenate(candidates).astype(np.int64, copy=False)
    floats = [np.ascontiguousarray(a, dtype=np.float64) for a in
              [inner, overlay.outer, centers, overlay.centers, radii, overlay.radii,
               barycentric, rule_weights, overlay.center]]
    inner, outer, centers, outer_centers, radii, outer_radii, bary, rule, center = floats
    ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
    handle = ctypes.c_void_p()
    counts = np.zeros(2, dtype=np.int64)
    lib = _geometry_library()
    code = lib.fsi_overlay_create(len(inner), *map(ptr, [inner, outer, centers,
        outer_centers, radii, outer_radii, offsets, indices]), len(rule), ptr(bary),
        ptr(rule), overlay.radius, ptr(center), tolerance, int(threads),
        ctypes.byref(handle), ptr(counts))
    return _copy_result(lib, handle, counts, code, 'spherical')


def _copy_result(lib, handle, counts, code, geometry):
    ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
    try:
        if code:
            raise RuntimeError('Native {} overlay returned {}'.format(geometry, code))
        nq, patches = map(int, counts)
        if nq == 0:
            raise ValueError('The two interface triangulations have no positive-area overlap')
        points = np.empty((nq, 3))
        weights = np.empty(nq)
        inner_faces = np.empty(nq, dtype=np.int64)
        outer_faces = np.empty(nq, dtype=np.int64)
        patch_offsets = np.empty(patches+1, dtype=np.int64)
        code = lib.fsi_overlay_copy(handle, *map(ptr, [points, weights, inner_faces,
                                                     outer_faces, patch_offsets]))
        if code:
            raise RuntimeError('Native {} overlay copy returned {}'.format(geometry, code))
        from spherical_overlay import OverlayQuadrature
        return OverlayQuadrature(points, weights, inner_faces, outer_faces, patch_offsets)
    finally:
        if handle.value:
            lib.fsi_overlay_free(handle)


@lru_cache(maxsize=1)
def _cylinder_library():
    lib = _geometry_library()
    integer, pointer = ctypes.c_int64, ctypes.c_void_p
    lib.fsi_cylinder_side.argtypes = ([integer]*3 + [pointer]*11 + [integer, pointer, pointer,
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(pointer), pointer])
    lib.fsi_cylinder_side.restype = ctypes.c_int
    lib.fsi_cylinder_cap.argtypes = ([integer]*2 + [pointer]*11 + [integer, pointer, pointer,
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(pointer), pointer])
    lib.fsi_cylinder_cap.restype = ctypes.c_int
    return lib


def cylinder_side(overlay, inner, angles, lower, upper, rule, threads):
    lib = _cylinder_library()
    boxes = overlay.side_boxes
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (inner, overlay.outer,
        angles, overlay.outer_angles, lower, upper, boxes.sorted_lower, boxes.prefix_upper,
        boxes.lower, boxes.upper)]
    ids = np.ascontiguousarray(boxes.order, dtype=np.int64)
    nodes, weights = rule
    sizes = np.zeros(2, dtype=np.int64)
    handle = ctypes.c_void_p()
    ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
    code = lib.fsi_cylinder_side(len(inner), len(overlay.outer), len(ids), *map(ptr, arrays),
        ptr(ids), len(nodes), ptr(nodes), ptr(weights), overlay.radius, threads,
        ctypes.byref(handle), ptr(sizes))
    return _copy_result(lib, handle, sizes, code, 'cylindrical')

def pack_cap_cells(cells):
    """Pack triangular interiors and circular segments; both retain face ownership."""
    offsets = np.zeros(len(cells)+1, dtype=np.int64)
    np.cumsum([len(c[2]) for c in cells], out=offsets[1:])
    planes = np.column_stack((np.concatenate([c[1] for c in cells]),
                              np.concatenate([c[2] for c in cells])))
    owners = np.asarray([c[0] for c in cells], dtype=np.int64)
    return offsets, np.ascontiguousarray(planes), owners


def cylinder_cap(inner, outer, boxes, rule, radius, z, threads):
    lib = _cylinder_library()
    inner_offsets, inner_planes, inner_owners = pack_cap_cells(inner)
    outer_offsets, outer_planes, outer_owners = outer
    lower = np.asarray([c[3] for c in inner])
    upper = np.asarray([c[4] for c in inner])
    ids = np.ascontiguousarray(boxes.order, dtype=np.int64)
    arrays = [inner_offsets, inner_planes, outer_offsets, outer_planes, lower, upper,
              boxes.sorted_lower, boxes.prefix_upper, boxes.lower, boxes.upper, ids]
    nodes, weights = rule
    sizes = np.zeros(2, dtype=np.int64)
    handle = ctypes.c_void_p()
    ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
    code = lib.fsi_cylinder_cap(len(inner_owners), len(outer_owners), *map(ptr, arrays),
        len(nodes), ptr(nodes), ptr(weights), radius, z, threads, ctypes.byref(handle), ptr(sizes))
    cap = _copy_result(lib, handle, sizes, code, 'flat cap')
    cap.inner_faces[:] = inner_owners[cap.inner_faces]
    cap.outer_faces[:] = outer_owners[cap.outer_faces]
    return cap
