"""Validated NumPy/ctypes boundary for the optional native interface kernel."""
import ctypes
from functools import lru_cache
import os

import numpy as np
from scipy import sparse
from build_native import native_path


@lru_cache(maxsize=1)
def _library():
    path=native_path()
    if not path.exists():
        raise RuntimeError('Native kernel is not built. Run: python package/build_native.py')
    library=ctypes.CDLL(str(path))
    kernel=library.fsi_interface_kernel
    kernel.argtypes=([ctypes.c_int64]+[ctypes.c_void_p]*13+
                     [ctypes.c_double]*3+[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p])
    kernel.restype=ctypes.c_int
    return library


def available():
    return native_path().exists()


def assemble_native(q, ci, co, vi, vo, pi, po, velocity, radius, mu, h, total,
                    penalty=10., center=None, threads=None, batch_patches=128):
    if not np.all(np.isfinite([radius,h,penalty,mu])) or radius<=0 or h<=0 or penalty<0 or mu<0:
        raise ValueError('Require radius,h > 0 and penalty,mu >= 0')
    if threads is None: threads=int(os.environ.get('FSI_NATIVE_THREADS','2'))
    if threads<1 or batch_patches<1: raise ValueError('threads and batch_patches must be positive')
    center=np.zeros(3) if center is None else np.asarray(center,dtype=float)
    integers=[np.ascontiguousarray(a,dtype=np.int64) for a in
              [q.patch_offsets,q.inner_faces,q.outer_faces,vi,vo,pi,po]]
    offsets,inner,outer,vi,vo,pi,po=integers
    ci,co,velocity,points,weights,center=[np.ascontiguousarray(a,dtype=np.float64)
        for a in [ci,co,velocity,q.points,q.weights,center]]
    if points.ndim!=2 or points.shape[1]!=3 or weights.ndim!=1 or velocity.ndim!=1:
        raise ValueError('Invalid quadrature or velocity shape')
    if any(a.ndim!=1 for a in [offsets,inner,outer]):
        raise ValueError('Offsets and face indices must be vectors')
    if center.shape!=(3,) or ci.ndim!=3 or co.ndim!=3 or ci.shape[1:]!=(4,4) or co.shape[1:]!=(4,4):
        raise ValueError('Invalid coefficient or center shape')
    if vi.shape!=(len(ci),30) or vo.shape!=(len(co),30) or pi.shape!=(len(ci),4) or po.shape!=(len(co),4):
        raise ValueError('Native backend requires the original P2/P1 tetrahedral dof layout')
    for indices in [vi,vo,pi,po]:
        if indices.min()<0 or indices.max()>=total: raise ValueError('Invalid global dof')
    if max(vi.max(),vo.max())>=len(velocity): raise ValueError('Velocity vector is too short')
    if len(inner)!=len(points) or len(outer)!=len(points) or len(weights)!=len(points):
        raise ValueError('Invalid quadrature lengths')
    if len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=len(points) or np.any(np.diff(offsets)<=0):
        raise ValueError('Invalid patch offsets')
    if inner.min()<0 or inner.max()>=len(ci) or outer.min()<0 or outer.max()>=len(co):
        raise ValueError('Invalid face ownership')
    for start,end in zip(offsets[:-1],offsets[1:]):
        if np.any(inner[start:end]!=inner[start]) or np.any(outer[start:end]!=outer[start]):
            raise ValueError('Each patch must have one element on each side')
    if not all(np.all(np.isfinite(a)) for a in [ci,co,velocity,points,weights,center]):
        raise ValueError('Native inputs must be finite')
    ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    levels=[]
    for first in range(0,q.patch_count,batch_patches):
        last=min(q.patch_count,first+batch_patches); count=last-first
        local=np.empty((count,68,68)); dofs=np.empty((count,68),dtype=np.int64)
        off=np.ascontiguousarray(offsets[first:last+1])
        code=_library().fsi_interface_kernel(count,*map(ptr,[off,points,weights,inner,outer,ci,co,vi,vo,pi,po,velocity,center]),
              radius,mu,penalty/h,threads,ptr(local),ptr(dofs))
        if code: raise RuntimeError(f'Native interface assembly returned {code}')
        block=sparse.coo_matrix((local.ravel(),(np.repeat(dofs,68,axis=1).ravel(),
                np.tile(dofs,(1,68)).ravel())),shape=(total,total)).tocsr()
        level=0
        while level<len(levels) and levels[level] is not None:
            block=levels[level]+block;levels[level]=None;level+=1
        if level==len(levels):levels.append(block)
        else:levels[level]=block
    result=sparse.csr_matrix((total,total))
    for block in levels:
        if block is not None:result=result+block
    result.eliminate_zeros()
    return result
