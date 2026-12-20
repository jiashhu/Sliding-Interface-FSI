"""Sparse matrix combination and selectable, stateful linear solver backends."""
import json
import os
from time import perf_counter

from block_solver import csr_matrix,ReusedLUGMRES,BlockGMRES,CoupledAMGBlocks


def configured_threads():
    """Explicit driver cap; benchmark affinity and native rows obey the same cap."""
    threads=int(os.environ.get('FSI_NUM_THREADS','16'))
    if not 1<=threads<=16:raise ValueError('FSI_NUM_THREADS must be in 1..16')
    return threads


_native_merge=None

def combine_interface_and_bulk(interface_matrix, matrices, offsets=None, backend=None):
    """Embed compact blocks and return one native sparse matrix for direct solve.

    Native rows are read through C++ pointers. Only the already assembled
    interface CSR buffers cross the adapter; no bulk CSR/COO conversion occurs.
    The reference path intentionally keeps the original legacy merge sequence.
    """
    import numpy as np
    from ngsolve import la
    backend=backend or os.environ.get('FSI_MERGE_BACKEND','native')
    if offsets is None:offsets=[(0,0)]*len(matrices)
    if len(offsets)!=len(matrices):raise ValueError('One offset per matrix required')
    if backend=='native':
        global _native_merge
        if _native_merge is None:
            from build_ngmerge import load
            _native_merge=load()
        interface=interface_matrix.tocsr(copy=False)
        threads=int(os.environ.get('FSI_NATIVE_THREADS',str(configured_threads())))
        return _native_merge.merge(matrices,[r for r,c in offsets],[c for r,c in offsets],
            interface.shape[0],np.asarray(interface.indptr,dtype=np.int64),
            np.asarray(interface.indices,dtype=np.int32),np.asarray(interface.data,dtype=np.float64),threads)
    if backend!='reference':raise ValueError('FSI_MERGE_BACKEND must be native or reference')
    # Pre-block path, including ws3's unsupported SumMatrix fallback.
    if all(tuple(o)==(0,0) for o in offsets) and all(m.height==interface_matrix.shape[0] and m.width==interface_matrix.shape[1] for m in matrices):
        bulk=matrices[0].CreateMatrix()
        expression=matrices[0].AsVector()
        for matrix in matrices[1:]:expression=expression+matrix.AsVector()
        bulk.AsVector().data=expression
        interface=interface_matrix.tocoo()
        native=la.SparseMatrixd.CreateFromCOO(interface.row,interface.col,interface.data,*interface.shape)
        expression=bulk+native
        if hasattr(expression,'CreateSparseMatrix'):return expression.CreateSparseMatrix()
        combined=(csr_matrix(bulk)+interface_matrix).tocoo()
    else:
        from scipy.sparse import coo_matrix
        combined=interface_matrix.copy()
        for matrix,(r,c) in zip(matrices,offsets):
            block=csr_matrix(matrix).tocoo()
            combined=combined+coo_matrix((block.data,(block.row+r,block.col+c)),shape=interface_matrix.shape)
        combined=combined.tocoo()
    return la.SparseMatrixd.CreateFromCOO(combined.row,combined.col,combined.data,*combined.shape)


class LinearSolverContext:
    def __init__(self, mesh, velocity_spaces, pressure_spaces, dt, mu, preferred_inverse=None):
        self.mode=os.environ.get('FSI_LINEAR_SOLVER','direct')
        self.rtol=float(os.environ.get('FSI_SOLVER_RTOL','1e-9'))
        if not 0<self.rtol<1:raise ValueError('FSI_SOLVER_RTOL must be between 0 and 1')
        self.setup_seconds=0.
        if self.mode in ['direct','reuse-lu']:
            self.solver=ReusedLUGMRES(self.rtol,
               max_reuse=1 if self.mode=='direct' else int(os.environ.get('FSI_LU_REUSE_STEPS','8')),
               maxiter=int(os.environ.get('FSI_LU_MAX_ITERATIONS','8')),
               inverse=os.environ.get('FSI_DIRECT_INVERSE',preferred_inverse))
        elif self.mode=='block-amg':
            start=perf_counter()
            self.blocks=CoupledAMGBlocks(mesh,velocity_spaces,pressure_spaces,dt,mu)
            self.setup_seconds=perf_counter()-start
            self.solver=BlockGMRES(self.blocks,rtol=self.rtol,
               maxiter=int(os.environ.get('FSI_GMRES_MAX_ITERATIONS','400')))
        elif self.mode=='upper-amg':
            from upper_amg_solver import UpperAMGSolver
            self.solver=UpperAMGSolver(mesh,velocity_spaces,pressure_spaces,dt,mu,
                rtol=self.rtol,restart=int(os.environ.get('FSI_UPPER_RESTART','60')),
                maxiter=int(os.environ.get('FSI_UPPER_MAX_ITERATIONS','240')),
                max_seconds=float(os.environ.get('FSI_UPPER_MAX_SECONDS','180')),
                reuse_steps=int(os.environ.get('FSI_UPPER_REUSE_STEPS','8')),
                velocity_cycles=int(os.environ.get('FSI_UPPER_VELOCITY_CYCLES','2')),
                pressure_cycles=int(os.environ.get('FSI_UPPER_PRESSURE_CYCLES','2')),
                velocity_smoothing=int(os.environ.get('FSI_UPPER_VELOCITY_SMOOTHING','1')),
                rotation_candidates=os.environ.get('FSI_UPPER_ROTATION_CANDIDATES','0')=='1',
                fallback=os.environ.get('FSI_UPPER_FALLBACK','1')=='1',
                threads=configured_threads(),inverse=os.environ.get('FSI_DIRECT_INVERSE',preferred_inverse),
                velocity_backend=os.environ.get('FSI_UPPER_VELOCITY_BACKEND','pyamg'),
                p1_neighbors=int(os.environ.get('FSI_UPPER_P1_NEIGHBORS','8')),
                preconditioning_side=os.environ.get('FSI_UPPER_SIDE','right'))
        else:raise ValueError('FSI_LINEAR_SOLVER must be direct, reuse-lu, block-amg, or upper-amg')
        self.stats=self.solver.stats

    def solve(self, matrix, rhs, freedofs, initial=None):
        if self.mode=='block-amg' and not self.blocks.ready:
            start=perf_counter();self.blocks.update(matrix,freedofs)
            self.setup_seconds+=perf_counter()-start
        result=self.solver.solve(matrix,rhs,freedofs,initial=initial)
        self.stats[-1]['initial_setup_seconds']=self.setup_seconds if len(self.stats)==1 else 0.
        if os.environ.get('FSI_SOLVER_VERBOSE')=='1':
            print('Linear solver '+json.dumps(self.stats[-1]),flush=True)
        return result


def append_rigid_body_block(matrix, columns, rows, corner):
    """Append the three rigid-body unknowns without exporting the fluid matrix."""
    import numpy as np
    from scipy.sparse import coo_matrix
    n=matrix.height
    columns=np.asarray(columns);rows=np.asarray(rows);corner=np.asarray(corner)
    if columns.shape!=(n,3) or rows.shape!=(3,n) or corner.shape!=(3,3):
        raise ValueError('Expected three rigid-body rows and columns')
    ir,ic=np.nonzero(columns);jr,jc=np.nonzero(rows)
    kr,kc=np.indices((3,3))
    tail=coo_matrix((np.concatenate([columns[ir,ic],rows[jr,jc],corner.ravel()]),
                   (np.concatenate([ir,n+jr,n+kr.ravel()]),
                    np.concatenate([n+ic,jc,n+kc.ravel()]))),shape=(n+3,n+3)).tocsr()
    return combine_interface_and_bulk(tail,[matrix],[(0,0)])
