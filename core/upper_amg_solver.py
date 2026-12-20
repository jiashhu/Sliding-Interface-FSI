"""Upper block GMRES with pressure MG, projected coarse modes and direct fallback.

The current matrix/RHS/Dirichlet restriction are never modified. All hierarchy,
regularization and coarse-mode operations below belong to the preconditioner.
Fixed V-cycle counts make each GMRES preconditioner a fixed linear operator.
"""
from time import perf_counter
import warnings
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor,lu_solve,LinAlgWarning
from scipy.sparse.linalg import LinearOperator
from block_solver import CoupledAMGBlocks,ReusedLUGMRES,compatible_gmres,csr_matrix
from solver_threads import direct_threads

class IterationBudget(RuntimeError):pass

class PressureMGBlocks(CoupledAMGBlocks):
    def __init__(self,mesh,velocity_spaces,pressure_spaces,dt,mu,velocity_cycles=2,pressure_cycles=2,velocity_smoothing=1,rotation_candidates=False,velocity_backend="pyamg",threads=16,p1_neighbors=8):
        super().__init__(mesh,velocity_spaces,pressure_spaces,dt,mu)
        from ngsolve import GridFunction,CF,x,y,z
        if rotation_candidates:
            combined=velocity_spaces[0]*velocity_spaces[1];field=GridFunction(combined)
            for rotation in [CF((0,-z,y)),CF((z,0,-x)),CF((-y,x,0))]:
                for component in field.components:component.Set(rotation)
                self.candidates.append(field.vec.FV().NumPy().copy())
        if velocity_backend not in ['pyamg','native-p1','native-p1-skew']:raise ValueError('Unknown velocity backend')
        self.velocity_backend=velocity_backend;self.threads=threads;self.p1_neighbors=p1_neighbors
        self.native_backend=velocity_backend in ['native-p1','native-p1-skew']
        self.p1_topology=None;self.velocity_spaces=velocity_spaces;self.mesh=mesh
        self.velocity_cycles=velocity_cycles;self.pressure_cycles=pressure_cycles
        self.velocity_smoothing=velocity_smoothing
        if min(velocity_cycles,pressure_cycles,velocity_smoothing)<1:raise ValueError('Cycle/smoothing counts must be positive')
        z=np.zeros((self.np,len(pressure_spaces)));offset=0
        for j,space in enumerate(pressure_spaces):
            field=GridFunction(space);field.Set(1)
            z[offset:offset+space.ndof,j]=field.vec.FV().NumPy();offset+=space.ndof
        self.pressure_modes=np.linalg.qr(z,mode='reduced')[0]
        self.reset_costs()

    def reset_costs(self):
        self.costs=dict(velocity_calls=0,pressure_calls=0,velocity_seconds=0.,pressure_seconds=0.)

    def project(self,b):
        z=self.pressure_modes
        return b-z@(z.T@b)

    def update(self,matrix,freedofs):
        import pyamg
        start=perf_counter();k=csr_matrix(matrix);nu=self.nu
        self.indices=np.flatnonzero(np.asarray(list(freedofs),dtype=bool)[:nu])
        ids=self.indices;f=k[:nu,:nu][ids][:,ids].tocsr()
        self.symmetric=((f+f.T)*.5).tocsr()
        kwargs=dict(symmetry='symmetric',max_coarse=64,strength=('symmetric',{'theta':.02}),
                    smooth=('jacobi',{'omega':4/3,'degree':2}),
                    presmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}),
                    postsmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}),coarse_solver='splu')
        velocity_kwargs=kwargs.copy()
        velocity_kwargs.update(presmoother=('gauss_seidel',{'sweep':'symmetric','iterations':self.velocity_smoothing}),
                               postsmoother=('gauss_seidel',{'sweep':'symmetric','iterations':self.velocity_smoothing}))
        if self.native_backend:
            self._build_native_velocity(f,ids)
        else:
            self.hierarchy=pyamg.smoothed_aggregation_solver(self.symmetric,
                B=np.column_stack(self.candidates)[ids],**velocity_kwargs)
            self.velocity_cycle=self.hierarchy.aspreconditioner(cycle='V')
        velocity_done=perf_counter()
        d=k[nu:nu+self.np,:nu][:,ids]
        if np.any(self.mass_diagonal[ids]<=0):raise RuntimeError('Velocity mass diagonal not positive')
        laplace=(d@sparse.diags(1/self.mass_diagonal[ids])@d.T).tocsr()
        self.regularization=float(laplace.diagonal().mean()*1e-8)
        if not np.isfinite(self.regularization) or self.regularization<=0:
            raise RuntimeError('Invalid pressure auxiliary regularization')
        self.pressure_operator=laplace+self.regularization*sparse.eye(self.np,format='csr')
        self.pressure_hierarchy=pyamg.smoothed_aggregation_solver(self.pressure_operator,
            B=self.pressure_modes,**kwargs)
        self.pressure_cycle=self.pressure_hierarchy.aspreconditioner(cycle='V')
        self.build_count+=1;self.ready=True
        self.setup_stats=dict(velocity_hierarchy_seconds=velocity_done-start,
            pressure_hierarchy_seconds=perf_counter()-velocity_done,
            velocity_levels=(self.native_velocity.stats['levels'] if self.native_backend else [int(x.A.shape[0]) for x in self.hierarchy.levels]),
            pressure_levels=[int(x.A.shape[0]) for x in self.pressure_hierarchy.levels],
            velocity_operator_complexity=(float((self.symmetric.nnz+self.native_velocity.coarse.nnz)/self.symmetric.nnz) if self.native_backend else float(self.hierarchy.operator_complexity())),
            pressure_operator_complexity=float(self.pressure_hierarchy.operator_complexity()),
            pressure_full_lu=False,pressure_coarse_size=int(self.pressure_hierarchy.levels[-1].A.shape[0]))
        self.setup_stats['velocity_candidates']=len(self.candidates)
        self.setup_stats['velocity_backend']=self.velocity_backend
        if self.native_backend:self.setup_stats['native_p1']=self.native_velocity.stats.copy()

    def _build_native_velocity(self, f, ids):
        from native_p1_velocity import P1Topology, NativeP1Velocity
        if self.p1_topology is None:
            self.p1_topology = P1Topology(self.mesh, self.velocity_spaces)
        skew = self.velocity_backend == 'native-p1-skew'
        self.native_velocity = NativeP1Velocity(
            self.p1_topology, self.symmetric, ids, self.threads, self.p1_neighbors,
            smoothing_matrix=f if skew else None)
        if skew:
            self.native_transpose = NativeP1Velocity(
                self.p1_topology, self.symmetric, ids, self.threads, self.p1_neighbors,
                smoothing_matrix=f.T.tocsr(), adjoint_of=self.native_velocity)
            rng = np.random.default_rng(812)
            x, y = rng.normal(size=(2, len(ids)))
            hx = self.native_velocity.apply(x, self.velocity_cycles, self.velocity_smoothing)
            hty = self.native_transpose.apply(y, self.velocity_cycles, self.velocity_smoothing)
            defect = abs(y@hx-x@hty)/max(np.linalg.norm(y)*np.linalg.norm(hx),1e-30)
            if defect > 2e-10:
                raise RuntimeError(f'Native transpose cycle adjoint defect: {defect:.3e}')
            self.native_velocity.stats['adjoint_defect'] = float(defect)

    def velocity_transpose_inverse(self, rhs):
        if self.velocity_backend != 'native-p1-skew':
            return self.velocity_inverse(rhs)
        start = perf_counter()
        result = np.zeros(self.nu)
        result[self.indices] = self.native_transpose.apply(
            np.asarray(rhs)[self.indices], self.velocity_cycles, self.velocity_smoothing)
        self.costs['velocity_calls'] += 1
        self.costs['velocity_seconds'] += perf_counter()-start
        return result

    def refresh_native_velocity(self,matrix,freedofs):
        """Refresh moving-interface velocity values; keep pressure hierarchy/factors."""
        if not self.native_backend or not self.ready:raise RuntimeError('Native refresh requires ready pressure blocks')
        start=perf_counter();k=csr_matrix(matrix)
        ids=np.flatnonzero(np.asarray(list(freedofs),dtype=bool)[:self.nu])
        if not np.array_equal(ids,self.indices):raise RuntimeError('Free mask changed during pressure reuse')
        f=k[:self.nu,:self.nu][ids][:,ids].tocsr();self.symmetric=((f+f.T)*.5).tocsr()
        self._build_native_velocity(f,ids)
        self.setup_stats.update(velocity_hierarchy_seconds=perf_counter()-start,pressure_hierarchy_seconds=0.,
            velocity_levels=self.native_velocity.stats['levels'],native_p1=self.native_velocity.stats.copy(),
            velocity_operator_complexity=float((self.symmetric.nnz+self.native_velocity.coarse.nnz)/self.symmetric.nnz))

    def velocity_inverse(self,rhs):
        start=perf_counter();b=np.asarray(rhs)[self.indices];x=np.zeros_like(b)
        if self.native_backend:x=self.native_velocity.apply(b,self.velocity_cycles,self.velocity_smoothing)
        else:
            for _ in range(self.velocity_cycles):x+=self.velocity_cycle@(b-self.symmetric@x)
        result=np.zeros(self.nu);result[self.indices]=x
        self.costs['velocity_calls']+=1;self.costs['velocity_seconds']+=perf_counter()-start
        return result

    def pressure_inverse(self,rhs):
        start=perf_counter();b=self.project(np.asarray(rhs));x=np.zeros_like(b)
        for _ in range(self.pressure_cycles):x+=self.pressure_cycle@(b-self.pressure_operator@x)
        result=x/self.dt;offset=0
        for size,(mass,factor,work,out) in zip(self.pressure_sizes,self.mass):
            part=slice(offset,offset+size);work.FV().NumPy()[:]=b[part];out.data=factor*work
            result[part]+=self.mu*out.FV().NumPy();offset+=size
        result=self.project(result)
        self.costs['pressure_calls']+=1;self.costs['pressure_seconds']+=perf_counter()-start
        return result


class UpperBlockPreconditioner:
    """One velocity inverse/application; pressure constants and tails coupled.

    Pressure complements are MG-treated. Both piecewise constant pressures and
    all physical tail variables form a <=6-dimensional dense Schur block.
    The small Schur rows use the adjoint of the fixed velocity inverse.
    """
    def __init__(self,k,free,blocks):
        start=perf_counter();self.blocks=blocks;nu=blocks.nu;np_=blocks.np
        nt=k.shape[0]-nu-np_
        if not 0<=nt<=4 or not np.all(free[nu:]):raise ValueError('Expected0..4 free constraint/rigid variables')
        self.nu=nu;self.np=np_;self.nt=nt;self.z=blocks.pressure_modes
        p=slice(nu,nu+np_);t=slice(nu+np_,k.shape[0])
        g=k[:nu,p];d=k[p,:nu];e=k[:nu,t].toarray();c=k[t,:nu]
        m=k[p,t].toarray();n=k[t,p].toarray();tt=k[t,t].toarray()
        H=blocks.velocity_inverse;HT=getattr(blocks,'velocity_transpose_inverse',H);R=blocks.pressure_inverse;project=blocks.project
        hz=np.column_stack([H(g@self.z[:,j]) for j in range(self.z.shape[1])])
        he=np.column_stack([H(e[:,j]) for j in range(nt)]) if nt else e
        pressure_image=np.column_stack((-d@hz,m-d@he))
        htd=np.column_stack([HT(d.T@self.z[:,j]) for j in range(self.z.shape[1])])
        htc=np.column_stack([HT(c[j,:].toarray().ravel()) for j in range(nt)]) if nt else e
        coarse_rows=np.vstack((-htd.T@g,n-htc.T@g))
        self.c=coarse_rows-(coarse_rows@self.z)@self.z.T
        coarse=np.vstack((self.z.T@pressure_image,
                          np.column_stack((n@self.z-c@hz,tt-c@he))))
        fine_columns=project(pressure_image)
        self.rb=np.column_stack([R(fine_columns[:,j]) for j in range(fine_columns.shape[1])])
        small=coarse-self.c@self.rb
        if not np.isfinite(small).all():raise RuntimeError('Non-finite pressure/constraint coarse matrix')
        with warnings.catch_warnings():
            warnings.simplefilter('error',LinAlgWarning);self.factor=lu_factor(small)
        self.g=g;self.e=e;self.calls=0;self.seconds=0.
        self.setup_seconds=perf_counter()-start;self.coarse_size=small.shape[0]

    def __call__(self,full):
        start=perf_counter();nu=self.nu;np_=self.np
        rp=full[nu:nu+np_];rt=full[nu+np_:]
        xp=self.blocks.pressure_inverse(rp)
        rc=np.r_[self.z.T@rp,rt]
        xc=lu_solve(self.factor,rc-self.c@xp)
        zp=xp-self.rb@xc+self.z@xc[:self.z.shape[1]]
        zt=xc[self.z.shape[1]:]
        zu=self.blocks.velocity_inverse(full[:nu]-self.g@zp-self.e@zt)
        self.calls+=1;self.seconds+=perf_counter()-start
        return np.r_[zu,zp,zt]


class UpperAMGSolver:
    """Bounded fixed-preconditioner GMRES, reused hierarchies, current-K fallback."""
    def __init__(self,mesh,velocity_spaces,pressure_spaces,dt,mu,rtol=1e-10,
                 restart=60,maxiter=240,max_seconds=180.,reuse_steps=8,
                 velocity_cycles=2,pressure_cycles=2,velocity_smoothing=1,rotation_candidates=False,fallback=True,threads=16,inverse=None,velocity_backend='pyamg',p1_neighbors=8,preconditioning_side='right'):
        if not 0<rtol<1 or min(restart,maxiter,reuse_steps)<1 or max_seconds<=0 or threads < 1:
            raise ValueError('Invalid upper solver budget')
        if preconditioning_side not in ['left','right']:raise ValueError('Unknown preconditioning side')
        self.preconditioning_side=preconditioning_side
        self.arguments=(mesh,velocity_spaces,pressure_spaces,dt,mu)
        self.velocity_backend=velocity_backend;self.p1_neighbors=p1_neighbors
        self.requested_rtol=rtol
        # Global Euclidean residual alone was insufficient for native pressure-field accuracy.
        self.native_backend=velocity_backend in ['native-p1','native-p1-skew']
        self.rtol=min(rtol,1e-12) if self.native_backend else rtol
        self.restart=restart;self.maxiter=maxiter;self.max_seconds=max_seconds
        self.reuse_steps=reuse_steps;self.cycles=(velocity_cycles,pressure_cycles)
        self.velocity_smoothing=velocity_smoothing
        self.rotation_candidates=rotation_candidates
        self.fallback=fallback;self.threads=threads;self.blocks=None;self.age=0
        self.direct=ReusedLUGMRES(rtol=rtol,max_reuse=1,inverse=inverse)
        self.previous=None;self.stats=[];self.signature=None;self.cooldown=0

    def solve(self,matrix,rhs,freedofs,initial=None):
        start=perf_counter();k=csr_matrix(matrix);b=np.asarray(rhs,dtype=float)
        free=np.asarray(list(freedofs),dtype=bool);ids=np.flatnonzero(free)
        if b.ndim!=1 or k.shape!=(len(b),len(b)) or len(free)!=len(b):raise ValueError('Matrix/RHS/free mask mismatch')
        a=k[ids][:,ids].tocsr();bf=b[ids];bnorm=max(float(np.linalg.norm(bf)),1e-30)
        signature=(k.shape,free.tobytes());history=[];attempt={};reason=None;pre=None;setup=0.
        try:
            if self.cooldown:
                self.cooldown-=1;raise IterationBudget('cooldown_after_failed_iteration')
            ts=perf_counter()
            if self.blocks is None:
                self.blocks=PressureMGBlocks(*self.arguments,velocity_cycles=self.cycles[0],pressure_cycles=self.cycles[1],velocity_smoothing=self.velocity_smoothing,rotation_candidates=self.rotation_candidates,velocity_backend=self.velocity_backend,threads=self.threads,p1_neighbors=self.p1_neighbors)
            self.blocks.reset_costs()
            rebuild=not self.blocks.ready or self.age>=self.reuse_steps or signature!=self.signature
            if rebuild:
                self.blocks.update(matrix,free);self.age=0;self.signature=signature
            elif self.native_backend:
                self.blocks.refresh_native_velocity(matrix,free)
            pre=UpperBlockPreconditioner(k,free,self.blocks)
            setup=perf_counter()-ts
            def apply(v):
                full=np.zeros(len(b));full[ids]=v
                return pre(full)[ids]
            inv=LinearOperator(a.shape,matvec=apply,dtype=float)
            operator=LinearOperator(a.shape,matvec=lambda y:a@inv.matvec(y),dtype=float)
            guess=initial if initial is not None else self.previous
            x0=np.zeros(len(ids)) if guess is None else np.asarray(guess)[ids].copy()
            residual=bf-a@x0
            initial_residual_norm=float(np.linalg.norm(residual))
            def report(value):
                physical=(float(value) if self.preconditioning_side=='left' else float(value)*initial_residual_norm/bnorm);history.append(physical)
                import os
                if os.environ.get('FSI_SOLVER_VERBOSE')=='1' and len(history)%20==0:
                    print('UPPER_GMRES iterations={} residual={:.3e} elapsed={:.3f}s'.format(len(history),physical,perf_counter()-start),flush=True)
                if physical>self.rtol:
                    if len(history)>=self.maxiter:raise IterationBudget('iteration_limit')
                    if perf_counter()-start>self.max_seconds:raise IterationBudget('elapsed_time_limit')
            if perf_counter()-start>self.max_seconds:raise IterationBudget('setup_time_limit')
            if np.linalg.norm(residual)<=self.rtol*bnorm:x=x0
            else:
                if self.preconditioning_side=='left':
                    # Accumulate in physical solution coordinates. SciPy still checks
                    # the current unpreconditioned residual against the same atol.
                    x,info=compatible_gmres(a,bf,M=inv,x0=x0,rtol=0.,atol=self.rtol*bnorm,
                        restart=self.restart,maxiter=max(1,(self.maxiter+self.restart-1)//self.restart),
                        callback=report,callback_type='pr_norm')
                else:
                    y,info=compatible_gmres(operator,residual,rtol=0.,atol=self.rtol*bnorm,
                        restart=self.restart,maxiter=max(1,(self.maxiter+self.restart-1)//self.restart),
                        callback=report,callback_type='pr_norm')
                    x=x0+inv.matvec(y)
                if info:raise IterationBudget('gmres_info_'+str(info))
            relative=float(np.linalg.norm(a@x-bf)/bnorm)
            if not np.isfinite(relative) or relative>max(5*self.rtol,1e-12):
                raise IterationBudget('current_matrix_true_residual_'+str(relative))
            result=np.zeros(len(b));result[ids]=x;self.previous=result.copy();self.age+=1
            record=dict(method='upper-gmres-pressure-mg',preconditioning_side=self.preconditioning_side,residual_history_kind=('left_preconditioned' if self.preconditioning_side=='left' else 'estimated_physical'),iterations=len(history),relative_residual=relative,
                requested_rtol=self.requested_rtol,effective_rtol=self.rtol,
                velocity_refreshed=(rebuild or self.native_backend),pressure_rebuilt=rebuild,
                setup_seconds=setup,total_seconds=perf_counter()-start,preconditioner_rebuilt=rebuild,
                hierarchy_builds=self.blocks.build_count,hierarchy_age=self.age,fallback=False,
                coarse_size=pre.coarse_size,preconditioner_calls=pre.calls,
                residual_history=history,**self.blocks.costs,**self.blocks.setup_stats)
            self.stats.append(record);return result
        except Exception as error:
            reason=repr(error)
            attempt=dict(reason=reason,iterations=len(history),elapsed_seconds=perf_counter()-start,
                         residual_history=history,setup_seconds=setup)
            if self.blocks is not None:
                if reason!="IterationBudget('cooldown_after_failed_iteration')":
                    attempt.update(self.blocks.costs)
                self.blocks.ready=False
            if not self.fallback:raise
        print('Upper AMG fallback to current-matrix direct solve: '+reason,flush=True)
        tf=perf_counter()
        with direct_threads(self.threads) as control:result=self.direct.solve(matrix,rhs,freedofs,initial)
        self.previous=result.copy();self.age=0
        # One following step avoids paying for an immediately repeated failure.
        if attempt['reason']!="IterationBudget('cooldown_after_failed_iteration')":self.cooldown=1
        record=dict(method='direct-fallback',iterations=attempt['iterations'],relative_residual=self.direct.stats[-1]['relative_residual'],
            requested_rtol=self.requested_rtol,effective_rtol=self.rtol,
            total_seconds=perf_counter()-start,setup_seconds=(setup if setup else attempt['elapsed_seconds'])+self.direct.stats[-1]['setup_seconds'],
            fallback=True,attempt=attempt,direct_seconds=perf_counter()-tf,direct=self.direct.stats[-1].copy(),direct_threads=control)
        self.stats.append(record);return result
