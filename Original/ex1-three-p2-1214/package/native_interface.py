"""C++ interface assembly with persistent row-local slots and incremental graphs.

Python validates buffers and owns the result arrays. Graph construction, zero
filtering, CSR generation and numerical scatter all run in C++. The legacy
NumPy/SciPy scatter remains explicitly selectable for regression comparisons.
"""
import ctypes
from functools import lru_cache
import operator
import os
import threading
from time import perf_counter

import numpy as np
from scipy import sparse
from native_interface_legacy import _library, available, assemble_native as assemble_native_legacy


def _pointer(array):
    return ctypes.c_void_p(array.ctypes.data)


@lru_cache(maxsize=1)
def _sparse_library():
    lib=_library();ptr=ctypes.c_void_p;i64=ctypes.c_int64;integer=ctypes.c_int
    lib.fsi_sparse_create.argtypes=[i64,i64]+[ptr]*7+[integer]
    lib.fsi_sparse_create.restype=ptr
    lib.fsi_sparse_destroy.argtypes=[ptr];lib.fsi_sparse_destroy.restype=None
    lib.fsi_sparse_matches.argtypes=[ptr,i64,i64]+[ptr]*7
    lib.fsi_sparse_matches.restype=integer
    lib.fsi_sparse_update.argtypes=[ptr,i64,i64]+[ptr]*7+[integer]
    lib.fsi_sparse_update.restype=integer
    lib.fsi_sparse_details.argtypes=[ptr,ptr,ptr];lib.fsi_sparse_details.restype=integer
    lib.fsi_sparse_assemble.argtypes=[ptr]+[ptr]*13+[ctypes.c_double]*3+[integer,integer]
    lib.fsi_sparse_assemble.restype=integer
    lib.fsi_sparse_assemble_normals.argtypes=[ptr]+[ptr]*14+[ctypes.c_double]*3+[integer,integer,ctypes.c_double]
    lib.fsi_sparse_assemble_normals.restype=integer
    lib.fsi_sparse_assemble_normals_curved.argtypes=lib.fsi_sparse_assemble_normals.argtypes
    lib.fsi_sparse_assemble_normals_curved.restype=integer
    lib.fsi_sparse_sizes.argtypes=[ptr,ptr];lib.fsi_sparse_sizes.restype=integer
    lib.fsi_sparse_export.argtypes=[ptr,ptr,ptr,ptr,integer];lib.fsi_sparse_export.restype=integer
    lib.fsi_sparse_active.argtypes=[ptr,ptr];lib.fsi_sparse_active.restype=integer
    lib.fsi_sparse_last_error.argtypes=[];lib.fsi_sparse_last_error.restype=ctypes.c_char_p
    return lib


def _check(lib,status):
    if status:
        message=lib.fsi_sparse_last_error().decode('utf-8',errors='replace')
        error=ValueError if status==1 else RuntimeError
        raise error('Native sparse interface: '+message)


def _prepare(q,ci,co,vi,vo,pi,po,velocity,radius,mu,h,total,penalty,center,threads,batch):
    total=operator.index(total);batch=operator.index(batch)
    threads=int(os.environ.get('FSI_NATIVE_THREADS','2')) if threads is None else operator.index(threads)
    if not 0<=total<=np.iinfo(np.int32).max or threads < 1 or batch<1:
        raise ValueError('Require supported matrix size, positive thread count, positive batch size')
    if not np.all(np.isfinite([radius,h,penalty,mu])) or radius<=0 or h<=0 or penalty<0 or mu<0:
        raise ValueError('Require radius,h > 0 and penalty,mu >= 0')
    center=np.zeros(3) if center is None else center
    offsets,inner,outer,vi,vo,pi,po=[np.ascontiguousarray(a,dtype=np.int64) for a in
        [q.patch_offsets,q.inner_faces,q.outer_faces,vi,vo,pi,po]]
    ci,co,velocity,points,weights,center=[np.ascontiguousarray(a,dtype=np.float64) for a in
        [ci,co,velocity,q.points,q.weights,center]]
    if points.ndim!=2 or points.shape[1]!=3 or weights.ndim!=1 or velocity.ndim!=1:
        raise ValueError('Invalid quadrature or velocity shape')
    if any(a.ndim!=1 for a in [offsets,inner,outer]):raise ValueError('Offsets and owners must be vectors')
    if center.shape!=(3,) or ci.shape[1:] not in ((4,4),(34,)) or co.shape[1:]!=ci.shape[1:]:
        raise ValueError('Invalid coefficient or center shape')
    if vi.shape!=(len(ci),30) or vo.shape!=(len(co),30) or pi.shape!=(len(ci),4) or po.shape!=(len(co),4):
        raise ValueError('Native interface requires the original P2/P1 tetrahedral layout')
    for indices in [vi,vo,pi,po]:
        if indices.size and (indices.min()<0 or indices.max()>=total):raise ValueError('Invalid global dof')
    if any(a.size and a.max()>=len(velocity) for a in [vi,vo]):raise ValueError('Velocity vector is too short')
    if len(inner)!=len(points) or len(outer)!=len(points) or len(weights)!=len(points):
        raise ValueError('Invalid quadrature lengths')
    if not len(offsets) or offsets[0]!=0 or offsets[-1]!=len(points) or np.any(np.diff(offsets)<=0):
        raise ValueError('Invalid patch offsets')
    if inner.size and (inner.min()<0 or inner.max()>=len(ci) or outer.min()<0 or outer.max()>=len(co)):
        raise ValueError('Invalid face ownership')
    if not all(np.all(np.isfinite(a)) for a in [ci,co,velocity,points,weights,center]):
        raise ValueError('Native inputs must be finite')
    graph=[offsets,inner,outer,vi,vo,pi,po]
    numeric=[offsets,points,weights,inner,outer,ci,co,vi,vo,pi,po,velocity,center]
    return total,threads,batch,graph,numeric


class NativeInterfacePlan:
    """Current-topology cache, with storage bounded by its observed high water.

    Geometry, weights, quadrature counts, velocity and coefficients are not
    cache keys: they are evaluated afresh. Changed pairs update only affected
    row graphs and row-local slots. Active-set or matrix-size changes rebuild
    safely. Returned arrays own their memory, including after plan replacement.
    """
    def __init__(self):
        self._handle=None;self._lib=None;self._lock=threading.RLock()
        self.build_count=0;self.last_stats={};self.active_dofs=np.empty(0,dtype=np.int64)
        self.full_build_count=0;self.incremental_update_count=0

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.fsi_sparse_destroy(self._handle);self._handle=None
            self.active_dofs=np.empty(0,dtype=np.int64)

    def __del__(self):
        try:self.close()
        except Exception:pass

    def assemble(self,q,ci,co,vi,vo,pi,po,velocity,radius,mu,h,total,
                 penalty=10.,center=None,threads=None,batch_patches=512,
                 normals=None,velocity_skew_sign=1.):
        with self._lock:
            started=perf_counter();self.last_stats={}
            total,threads,batch,graph,numeric=_prepare(q,ci,co,vi,vo,pi,po,velocity,
                radius,mu,h,total,penalty,center,threads,batch_patches)
            if normals is not None:
                normals=np.ascontiguousarray(normals,dtype=np.float64)
                if normals.shape!=numeric[1].shape or not np.all(np.isfinite(normals)):
                    raise ValueError('Expected one finite three-component normal per quadrature point')
                if not np.allclose(np.einsum('ij,ij->i',normals,normals),1.,rtol=0,atol=1e-12):
                    raise ValueError('Interface normals must have unit length')
            elif velocity_skew_sign!=1:
                raise ValueError('A signed velocity form requires explicit normals')
            lib=_sparse_library();self._lib=lib
            patches=len(graph[0])-1;graph_ptrs=list(map(_pointer,graph))
            if not self._handle:
                self._handle=lib.fsi_sparse_create(patches,total,*graph_ptrs,threads)
                if not self._handle:_check(lib,2)
            else:
                try:_check(lib,lib.fsi_sparse_update(self._handle,patches,total,*graph_ptrs,threads))
                except Exception:
                    # An interrupted update may have changed graph ownership.
                    # Retire it; independently owned old results stay valid.
                    self.close();raise
            detail=np.empty(8,dtype=np.int64);timing=np.empty(5)
            _check(lib,lib.fsi_sparse_details(self._handle,_pointer(detail),_pointer(timing)))
            mode=['full','exact','incremental'][int(detail[0])];reused=mode=='exact'
            if not reused:self.build_count+=1
            if mode=='full':self.full_build_count+=1
            if mode=='incremental':self.incremental_update_count+=1
            prepared=perf_counter()
            if normals is None:
                if numeric[5].ndim==2: raise ValueError("Curved elements require normals")
                _check(lib,lib.fsi_sparse_assemble(self._handle,*map(_pointer,numeric),
                    radius,mu,penalty/h,threads,batch))
            else:
                kernel=lib.fsi_sparse_assemble_normals_curved if numeric[5].ndim==2 else lib.fsi_sparse_assemble_normals
                _check(lib,kernel(self._handle,*map(_pointer,numeric),
                    _pointer(normals),radius,mu,penalty/h,threads,batch,velocity_skew_sign))
            integrated=perf_counter()
            info=np.empty(8,dtype=np.int64)
            _check(lib,lib.fsi_sparse_sizes(self._handle,_pointer(info)))
            na,structural,nonzero,slotbytes,workspace,graphbytes,metadata,workspace_capacity=map(int,info)
            if not reused:
                self.active_dofs=np.empty(na,dtype=np.int64)
                _check(lib,lib.fsi_sparse_active(self._handle,_pointer(self.active_dofs)))
                self.active_dofs.flags.writeable=False
            indptr=np.empty(total+1,dtype=np.int64)
            indices=np.empty(nonzero,dtype=np.int32);values=np.empty(nonzero)
            _check(lib,lib.fsi_sparse_export(self._handle,_pointer(indptr),_pointer(indices),_pointer(values),threads))
            result=sparse.csr_matrix((values,indices,indptr),shape=(total,total),copy=False)
            self.last_stats=dict(cache_reused=reused,cache_build_count=self.build_count,
                patches=patches,active_dofs=na,total_dofs=total,structural_nonzeros=structural,
                numeric_nonzeros=nonzero,slot_bytes=slotbytes,workspace_bytes=workspace,
                compact_graph_bytes=graphbytes,metadata_bytes=metadata,threads=threads,batch_patches=batch,
                prepare_seconds=prepared-started,integrate_scatter_seconds=integrated-prepared,
                export_seconds=perf_counter()-integrated,total_seconds=perf_counter()-started)
            self.last_stats.update(update_mode=mode,full_build_count=self.full_build_count,
                incremental_update_count=self.incremental_update_count,
                candidate_rows=int(detail[1]),changed_rows=int(detail[2]),
                retained_pairs=int(detail[3]),added_pairs=int(detail[4]),removed_pairs=int(detail[5]),
                row_storage_capacity_bytes=int(detail[7]),workspace_capacity_bytes=workspace_capacity,
                update_phase_seconds=dict(zip(['metadata','links','row_graphs','row_slots','total'],map(float,timing))))
            result.fsi_assembly_stats=self.last_stats.copy()
            return result


_default_plan=NativeInterfacePlan()


def assemble_native(q,ci,co,vi,vo,pi,po,velocity,radius,mu,h,total,
                    penalty=10.,center=None,threads=None,batch_patches=None,
                    plan=None,sparse_backend=None):
    mode=sparse_backend or os.environ.get('FSI_INTERFACE_SPARSE_BACKEND','csr')
    if mode=='legacy':
        return assemble_native_legacy(q,ci,co,vi,vo,pi,po,velocity,radius,mu,h,total,
            penalty=penalty,center=center,threads=threads,batch_patches=128 if batch_patches is None else batch_patches)
    if mode!='csr':raise ValueError('FSI_INTERFACE_SPARSE_BACKEND must be csr or legacy')
    return (_default_plan if plan is None else plan).assemble(q,ci,co,vi,vo,pi,po,velocity,
        radius,mu,h,total,penalty=penalty,center=center,threads=threads,batch_patches=512 if batch_patches is None else batch_patches)


def clear_interface_cache():
    """Release the default graph/slot cache; previously returned matrices survive."""
    _default_plan.close()
