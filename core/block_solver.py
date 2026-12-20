"""Frozen elliptic multigrid blocks and a small exact constraint Schur solve.

Provides block GMRES with coupled velocity AMG, and a separate controlled LU
reuse backend. Both retain reusable setup and check the current true residual.
"""
from dataclasses import dataclass, asdict
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres
import inspect


# SciPy <=1.11 calls relative tolerance ``tol``. Newer releases use ``rtol``.
# Select once, without changing tolerance values or catching solver failures.
_relative_tolerance_keyword = 'rtol' if 'rtol' in inspect.signature(gmres).parameters else 'tol'


def compatible_gmres(*args, rtol, **kwargs):
    kwargs[_relative_tolerance_keyword] = rtol
    return gmres(*args, **kwargs)


@dataclass
class SolveStats:
    method: str
    iterations: int
    relative_residual: float
    setup_seconds: float
    solve_seconds: float
    reused_elliptic_setup: bool


def csr_matrix(matrix):
    if sparse.issparse(matrix): return matrix.tocsr()
    if hasattr(matrix, 'csr'): return matrix.csr
    return sparse.csr_matrix(matrix.CSR(), shape=(matrix.height,matrix.width))


class BlockGMRES:
    """Block approximate LU with an exact dense Schur complement for tails.

    Pressure preconditioning is supplied by the elliptic block provider.
    CoupledAMGBlocks combines pressure mass and coupled Laplace inverses.
    The global pressure mean and optional three rigid rotation unknowns are
    coupled through their actual matrix entries, not by arbitrary diagonals.
    """
    def __init__(self, elliptic, rtol=1e-9, restart=80, maxiter=600):
        self.elliptic=elliptic;self.rtol=rtol;self.restart=restart;self.maxiter=maxiter
        self.previous=None;self.stats=[]

    def solve(self, matrix, rhs, freedofs, initial=None):
        t0=perf_counter();k=csr_matrix(matrix)
        b=np.asarray(rhs,dtype=float)
        free=np.asarray(list(freedofs),dtype=bool)
        if len(free)!=len(b) or k.shape!=(len(b),len(b)):raise ValueError('Matrix/free-dof size mismatch')
        nu,np_=self.elliptic.nu,self.elliptic.np
        nt=len(b)-nu-np_
        if not 1<=nt<=4:raise ValueError('Expected mean multiplier and up to three body variables')
        # Restriction to free velocity indices is applied inside the full inverse.
        pressure=slice(nu,nu+np_);tail=slice(nu+np_,len(b))
        if not np.all(free[nu:]):raise ValueError('Pressure and tail dofs must be free')
        g=k[:nu,pressure];d=k[pressure,:nu]
        eut=k[:nu,tail];etu=k[tail,:nu]
        ppt=k[pressure,tail].toarray();ptp=k[tail,pressure].toarray()
        tt=k[tail,tail].toarray()
        H=self.elliptic.velocity_inverse;R=self.elliptic.pressure_inverse
        he=np.column_stack([H(eut[:,j].toarray().ravel()) for j in range(nt)])
        # S_pt = K_pt-D H K_ut, S_tp = K_tp-K_tu H K_up.
        spt=ppt-d@he
        # H is a symmetric elliptic approximation. Its transpose action is H.
        # h_tu retains the full coupling to all pressure unknowns.
        htu=np.column_stack([H(etu[j,:].toarray().ravel()) for j in range(nt)])
        stp=ptp-htu.T@g
        stt=tt-etu@he
        rspt=np.column_stack([R(spt[:,j]) for j in range(nt)])
        small=stt-stp@rspt
        factor=lu_factor(small)

        def apply(full):
            hu=H(full[:nu]);rp=full[pressure]-d@hu;rt=full[tail]-etu@hu
            zp=R(rp);zt=lu_solve(factor,rt-stp@zp)
            zp-=rspt@zt
            zu=hu-H(g@zp+eut@zt)
            result=np.concatenate((zu,zp,zt));result[~free]=0
            return result

        indices=np.flatnonzero(free);a=k[indices][:,indices].tocsr()
        def pre(v):
            full=np.zeros(len(b));full[indices]=v
            return apply(full)[indices]
        inv=LinearOperator(a.shape,matvec=pre,dtype=float)
        # Right preconditioning makes GMRES minimize the actual algebraic residual.
        operator=LinearOperator(a.shape,matvec=lambda y:a@inv.matvec(y),dtype=float)
        guess=initial if initial is not None else self.previous
        x0=np.zeros(len(indices)) if guess is None else np.asarray(guess)[indices].copy()
        reduced=b[indices]-a@x0
        history=[];setup=perf_counter()-t0;t1=perf_counter()
        def report(residual):
            history.append(float(residual))
            import os
            if os.environ.get('FSI_SOLVER_VERBOSE')=='1' and len(history)%20==0:
                print('GMRES',len(history),'relative inner residual',residual,flush=True)
        y,info=compatible_gmres(operator,reduced,rtol=self.rtol,atol=0,restart=self.restart,
                     maxiter=max(1,(self.maxiter+self.restart-1)//self.restart),
                     callback=report,callback_type='pr_norm')
        x=x0+inv.matvec(y)
        relative=np.linalg.norm(a@x-b[indices])/max(np.linalg.norm(b[indices]),1e-30)
        elapsed=perf_counter()-t1
        stats=SolveStats('block-gmres-amg',len(history),float(relative),setup,elapsed,len(self.stats)>0)
        self.stats.append(asdict(stats))
        if info!=0 or relative>max(5*self.rtol,1e-12):
            raise RuntimeError(f'Block GMRES failed: info={info}, true relative residual={relative:.3e}, iterations={len(history)}')
        result=np.zeros(len(b));result[indices]=x;self.previous=result.copy()
        return result


class CoupledAMGBlocks:
    """Frozen SA hierarchy containing both domains and the interface penalty.

    PyAMG is optional and imported only for this backend. The pressure Laplace
    approximation D diag(M_u)^{-1} D.T and its factorization are reused, with a
    balanced correction for the relative constant pressure of the two pieces.
    """
    def __init__(self, mesh, velocity_spaces, pressure_spaces, dt, mu):
        from ngsolve import BilinearForm,GridFunction,CF,InnerProduct,dx
        self.velocity_sizes=[v.ndof for v in velocity_spaces]
        self.pressure_sizes=[p.ndof for p in pressure_spaces]
        self.nu=sum(self.velocity_sizes);self.np=sum(self.pressure_sizes)
        self.dt=dt;self.mu=mu;self.build_count=0
        self.mass=[];self.mass_diagonal=[];self.candidates=[]
        for vspace in velocity_spaces:
            u,v=vspace.TnT();mass=BilinearForm(vspace);mass+=InnerProduct(u,v)*dx;mass.Assemble()
            self.mass_diagonal.extend(csr_matrix(mass.mat).diagonal())
        self.mass_diagonal=np.asarray(self.mass_diagonal)
        combined=velocity_spaces[0]*velocity_spaces[1];gf=GridFunction(combined)
        for field in [CF((1,0,0)),CF((0,1,0)),CF((0,0,1))]:
            for component in gf.components:component.Set(field)
            self.candidates.append(gf.vec.FV().NumPy().copy())
        for pspace in pressure_spaces:
            p,q=pspace.TnT();mass=BilinearForm(pspace,symmetric=True);mass+=p*q*dx;mass.Assemble()
            self.mass.append((mass,mass.mat.Inverse(pspace.FreeDofs(),inverse='sparsecholesky'),
                              mass.mat.CreateRowVector(),mass.mat.CreateColVector()))
        self.ready=False

    def update(self, matrix, freedofs):
        try: import pyamg
        except ImportError as error:
            raise RuntimeError('block-amg requires PyAMG. Install requirements-performance.txt in your environment.') from error
        from scipy.sparse.linalg import splu
        k=csr_matrix(matrix);nu=self.nu
        self.indices=np.flatnonzero(np.asarray(list(freedofs),dtype=bool)[:nu])
        ids=self.indices;f=k[:nu,:nu][ids][:,ids].tocsr();self.symmetric=(f+f.T)*.5
        candidates=np.column_stack(self.candidates)[ids]
        self.hierarchy=pyamg.smoothed_aggregation_solver(self.symmetric,B=candidates,
            symmetry='symmetric',max_coarse=100,strength=('symmetric',{'theta':.02}),
            smooth=('jacobi',{'omega':4/3,'degree':2}),
            presmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}),
            postsmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}),coarse_solver='splu')
        self.velocity_cycle=self.hierarchy.aspreconditioner(cycle='V')
        d=k[nu:nu+self.np,:nu][:,ids]
        laplace=(d@sparse.diags(1/self.mass_diagonal[ids])@d.T).tocsc()
        # The mean multiplier handles the global constant. This small positive
        # regularization permits a reusable Laplace factorization before that solve.
        self.regularization=float(laplace.diagonal().mean()*1e-8)
        self.laplace_factor=splu(laplace+self.regularization*sparse.eye(self.np,format='csc'))
        moments=k[nu:nu+self.np,nu+self.np].toarray().ravel()
        self.relative_constant=np.ones(self.np)
        split=self.pressure_sizes[0]
        self.relative_constant[split:]=-moments[:split].sum()/moments[split:].sum()
        g=k[:nu,nu:nu+self.np]
        self.coarse_image=-k[nu:nu+self.np,:nu]@self.velocity_inverse(g@self.relative_constant)
        self.coarse_energy=float(self.relative_constant@self.coarse_image)
        if not np.isfinite(self.coarse_energy) or self.coarse_energy<=0:
            raise RuntimeError('Relative pressure coarse mode is not positive')
        self.build_count+=1;self.ready=True

    def velocity_inverse(self, rhs):
        b=rhs[self.indices];x=self.velocity_cycle@b
        x+=self.velocity_cycle@(b-self.symmetric@x)
        result=np.zeros(self.nu);result[self.indices]=x
        return result

    def _base_pressure_inverse(self, rhs):
        result=self.laplace_factor.solve(rhs)/self.dt;offset=0
        for size,(mass,factor,b,x) in zip(self.pressure_sizes,self.mass):
            part=slice(offset,offset+size);b.FV().NumPy()[:]=rhs[part];x.data=factor*b
            result[part]+=self.mu*x.FV().NumPy();offset+=size
        return result

    def pressure_inverse(self, rhs):
        z,y,s=self.relative_constant,self.coarse_image,self.coarse_energy
        coarse=float(z@rhs/s);x=self._base_pressure_inverse(rhs-y*coarse)
        return x+z*(coarse-y@x/s)


class ReusedLUGMRES:
    """Reuse a previous exact LU as a preconditioner for the current matrix.

    The first solve and bounded refreshes factor the current matrix. Between
    refreshes GMRES uses the current operator and checks its true residual.
    A changed matrix is never solved by simply applying an old factorization.
    """
    def __init__(self, rtol=1e-9, max_reuse=8, maxiter=40, inverse=None):
        if not 0<rtol<1 or max_reuse<1 or maxiter<1:
            raise ValueError('Invalid tolerance or reuse/iteration limit')
        self.rtol=rtol;self.max_reuse=max_reuse;self.maxiter=maxiter
        self.inverse=inverse;self.inverse_used=None
        self.factor=None;self.previous=None;self.age=0;self.factorizations=0;self.stats=[]

    def _factorize(self, matrix, free):
        from ngsolve import la,BitArray
        # A refresh no longer needs the old factor. Release it before allocating
        # the next one, rather than keeping two large LU factorizations alive.
        self.factor=None
        self.ngmatrix=None
        if hasattr(matrix,'CSR'):
            self.ngmatrix=matrix
        else:
            a=csr_matrix(matrix);coo=a.tocoo()
            self.ngmatrix=la.SparseMatrixd.CreateFromCOO(coo.row,coo.col,coo.data,a.shape[0],a.shape[1])
        default_inverse=self.ngmatrix.GetInverseType()
        flags={'freedofs':BitArray(list(free))}
        if self.inverse is not None:flags['inverse']=self.inverse
        try:
            self.factor=self.ngmatrix.Inverse(**flags)
            self.inverse_used=self.inverse or 'ngsolve-default'
        except Exception as error:
            if self.inverse=='pardiso' and 'not available' in str(error):
                fallback=default_inverse if default_inverse!='pardiso' else 'umfpack'
                self.factor=self.ngmatrix.Inverse(freedofs=flags['freedofs'],inverse=fallback)
                self.inverse_used=fallback+' (pardiso unavailable)'
            else:raise
        self.factor_indices=np.flatnonzero(free)
        self.input=self.ngmatrix.CreateRowVector();self.output=self.ngmatrix.CreateColVector()
        self.age=0;self.factorizations+=1

    def _inverse(self, b):
        self.input[:]=0
        self.input.FV().NumPy()[self.factor_indices]=b
        self.output.data=self.factor*self.input
        return self.output.FV().NumPy()[self.factor_indices].copy()

    def solve(self, matrix, rhs, freedofs, initial=None):
        start=perf_counter();k=csr_matrix(matrix);b=np.asarray(rhs,dtype=float)
        free=np.asarray(list(freedofs),dtype=bool)
        if b.ndim!=1 or len(free)!=len(b) or k.shape!=(len(b),len(b)):
            raise ValueError('Matrix/free-dof size mismatch')
        ids=np.flatnonzero(free)
        bf=b[ids]
        if self.max_reuse==1:
            tf=perf_counter();self._factorize(matrix,free);setup=perf_counter()-tf
            x=self._inverse(bf);result=np.zeros(len(b));result[ids]=x
            relative=float(np.linalg.norm((k@result-b)[ids])/max(np.linalg.norm(bf),1e-30))
            if not np.isfinite(relative) or relative>max(5*self.rtol,1e-12):
                raise RuntimeError(f'Linear solve failed true residual check: {relative:.3e}')
            self.previous=result.copy()
            self.stats.append({'method':'direct','iterations':0,'relative_residual':relative,
                'setup_seconds':setup,'total_seconds':perf_counter()-start,
                'preconditioner_rebuilt':True,'rebuild_reason':'initial' if self.factorizations==1 else 'reuse_limit',
                'factorizations':self.factorizations,'direct_inverse':self.inverse_used})
            return result
        a=k[ids][:,ids].tocsr()
        signature=(len(free),free.tobytes())
        rebuild=(self.factor is None or self.age>=self.max_reuse or getattr(self,'signature',None)!=signature)
        reason='initial' if self.factor is None else ('reuse_limit' if rebuild else None)
        setup=perf_counter()-start;iterations=[]
        if not rebuild:
            guess=initial if initial is not None else self.previous
            x0=np.zeros(len(ids)) if guess is None else np.asarray(guess)[ids].copy()
            residual=bf-a@x0
            operator=LinearOperator(a.shape,matvec=lambda v:a@self._inverse(v),dtype=float)
            y,info=compatible_gmres(operator,residual,rtol=self.rtol,atol=0,restart=self.maxiter,
                         maxiter=1,callback=lambda value:iterations.append(float(value)),callback_type='pr_norm')
            x=x0+self._inverse(y)
            rel=np.linalg.norm(a@x-bf)/max(np.linalg.norm(bf),1e-30)
            if info!=0 or not np.isfinite(rel) or rel>max(5*self.rtol,1e-12):
                rebuild=True;reason='iteration_limit_or_residual'
        if rebuild:
            tf=perf_counter();self._factorize(matrix,free);setup+=perf_counter()-tf
            self.signature=signature;x=self._inverse(bf)
        rel=float(np.linalg.norm(a@x-bf)/max(np.linalg.norm(bf),1e-30))
        if not np.isfinite(rel) or rel>max(5*self.rtol,1e-12):
            raise RuntimeError(f'Linear solve failed true residual check: {rel:.3e}')
        self.age+=1;result=np.zeros(len(b));result[ids]=x;self.previous=result.copy()
        self.stats.append({'method':'direct' if self.max_reuse==1 else 'reused-lu-gmres','iterations':len(iterations),
            'relative_residual':rel,'setup_seconds':setup,'total_seconds':perf_counter()-start,
            'preconditioner_rebuilt':rebuild,'rebuild_reason':reason,'factorizations':self.factorizations,
            'direct_inverse':self.inverse_used})
        return result
