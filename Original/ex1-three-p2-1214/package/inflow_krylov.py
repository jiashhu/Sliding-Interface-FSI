"""Equilibrated and residual-checked GMRES for the open cylindrical outlet."""
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator

from block_solver import compatible_gmres, csr_matrix
from upper_amg_solver import PressureMGBlocks, UpperBlockPreconditioner


def equilibrate(matrix, sweeps=3):
    """Symmetric diagonal scaling of the free system; does not change K."""
    s = np.ones(matrix.shape[0])
    absolute = abs(matrix)
    for _ in range(sweeps):
        weighted = absolute.multiply(s).tocsr()
        rowmax = np.asarray(weighted.max(axis=1).toarray()).ravel()*s
        if np.any(rowmax<=0) or not np.isfinite(rowmax).all():
            raise RuntimeError('Empty or invalid row in free inflow equations')
        s /= np.sqrt(rowmax)
    return s


class InflowKrylov:
    """Pressure AMG plus coupled native P1, optionally reused on adjacent steps."""

    def __init__(self, arguments, threads, cycles=1, scale=True, reuse=False,
                 maxiter=440, restart=220, tol=1e-12, max_refinements=6, rebuild_pressure=False):
        if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
            raise RuntimeError('Inflow GMRES needs extended accumulation precision')
        self.arguments = arguments
        self.threads = threads
        self.cycles = cycles
        self.scale = scale
        self.reuse = reuse
        self.maxiter = maxiter
        self.restart = restart
        self.tol = tol
        self.max_refinements = max_refinements
        self.rebuild_pressure = rebuild_pressure
        self.blocks = None
        self.previous = None
        self.previous2 = None
        self.stats = []

    def solve(self, matrix, rhs, free, initial=None, strict=True):
        total_start = perf_counter()
        k = csr_matrix(matrix)
        free = np.asarray(list(free), dtype=bool)
        ids = np.flatnonzero(free)
        a = k[ids][:, ids].tocsr()
        a.sort_indices()
        b = np.asarray(rhs)[ids]
        nu = sum(v.ndof for v in self.arguments[1])
        nfree_u = np.searchsorted(ids, nu)
        if initial is not None:
            x0 = np.asarray(initial,dtype=float)[ids].copy()
        else:
            x0 = np.zeros_like(b) if self.previous is None else self.previous.copy()
        if self.previous2 is not None:
            candidate = 2*self.previous-self.previous2
            if np.linalg.norm(b-a@candidate)<np.linalg.norm(b-a@x0):
                x0 = candidate
        scale_start = perf_counter()
        s = equilibrate(a) if self.scale else np.ones(len(b))
        scaled = a.multiply(s).tocsr().multiply(s[:, None]).tocsr() if self.scale else a
        scale_seconds = perf_counter()-scale_start
        restriction_guess_seconds = scale_start-total_start
        norms = float(np.linalg.norm(b))
        if norms==0:
            raise RuntimeError('Validation expected nonzero free RHS')
        scaled_b = s*b
        scaled_norm = np.linalg.norm(scaled_b)
        extended = a.astype(np.longdouble)
        b_extended = b.astype(np.longdouble)
        attempts = []
        refresh = self.blocks is None or not self.reuse
        x = x0
        for _ in range(2):
            start = perf_counter()
            if self.blocks is None:
                self.blocks = PressureMGBlocks(*self.arguments, velocity_cycles=self.cycles,
                    pressure_cycles=2, velocity_backend='native-p1', threads=self.threads)
            self.blocks.reset_costs()
            first_build = not self.blocks.ready
            if first_build:
                self.blocks.update(matrix, free)
            elif refresh:
                self.blocks.refresh_native_velocity(matrix, free)
            if self.rebuild_pressure and not first_build:
                self.blocks.refresh_pressure(k)
            pre = UpperBlockPreconditioner(k, free, self.blocks)
            setup = perf_counter()-start

            def apply(vector):
                work = np.zeros(len(free))
                work[ids] = vector/s
                return pre(work)[ids]/s

            inverse = LinearOperator(a.shape, matvec=apply, dtype=float)
            history = []
            start = perf_counter()
            y, info = compatible_gmres(scaled, scaled_b, M=inverse, x0=x/s,
                rtol=0., atol=2e-13*scaled_norm, restart=self.restart,
                maxiter=max(1, self.maxiter//self.restart), callback=history.append,
                callback_type='pr_norm')
            x = s*y
            gmres_seconds = perf_counter()-start
            start = perf_counter()

            def residual(vector):
                return b_extended-extended@vector.astype(np.longdouble)

            errors = []
            refinement_iterations = 0
            r = residual(x)
            main_residual = float(np.linalg.norm(r)/norms)
            scaled_residual = float(np.linalg.norm(s*r)/scaled_norm)
            for _ in range(self.max_refinements if self.scale else 0):
                rel = float(np.linalg.norm(r)/norms)
                if rel <= self.tol:
                    break
                if rel > 1e-3:
                    break
                errors.append(rel)
                target = np.asarray(s*r, dtype=float)
                delta_trace = []
                delta, delta_info = compatible_gmres(scaled, target, M=inverse,
                    rtol=.02, atol=0., restart=min(100, self.restart), maxiter=1,
                    callback=delta_trace.append, callback_type='pr_norm')
                refinement_iterations += len(delta_trace)
                candidate = np.asarray(x.astype(np.longdouble)+s.astype(np.longdouble)*delta,
                                       dtype=float)
                candidate_residual = residual(candidate)
                if np.linalg.norm(candidate_residual) >= np.linalg.norm(r):
                    break
                x, r = candidate, candidate_residual
            plain = b-a@x
            relative = float(np.linalg.norm(r)/norms)
            relative_double = float(np.linalg.norm(plain)/norms)
            attempts.append(dict(setup_seconds=setup, gmres_seconds=gmres_seconds,
                residual_seconds=perf_counter()-start, estimate_last=float(history[-1]) if history else 0.,
                gmres_info=int(info), iterations=len(history), refinement_iterations=refinement_iterations,
                main_residual=main_residual, main_scaled_residual=scaled_residual,
                pressure_rebuilt=(first_build or self.rebuild_pressure),
                residual_history=[float(r) for r in history],
                true_residual=relative, double_residual=relative_double,
                residual_before_corrections=errors, velocity_refreshed=refresh,
                costs=self.blocks.costs.copy(), setup=self.blocks.setup_stats.copy()))
            if relative <= self.tol or refresh:
                break
            refresh = True
        rscale = np.asarray(abs(a)@abs(x))+abs(b)
        row_backward = np.divide(abs(np.asarray(r, dtype=float)), rscale, out=np.zeros_like(b), where=rscale>0)
        stats = dict(method="inflow-gmres", fallback=False, relative_residual=relative,
            iterations=sum(a["iterations"]+a["refinement_iterations"] for a in attempts),
            total_seconds=perf_counter()-total_start, scaling_seconds=scale_seconds,
            restriction_guess_seconds=restriction_guess_seconds,
            true_residual=relative, double_residual=relative_double, rhs_norm=norms,
            residual_reassociation=float(np.linalg.norm(plain-r)/norms),
            abs_ax_to_rhs=float(np.linalg.norm(rscale)/norms),
            momentum_residual=float(np.linalg.norm(r[:nfree_u])/norms),
            continuity_residual=float(np.linalg.norm(r[nfree_u:])/norms),
            componentwise_backward_error=float(row_backward.max()),
            scaling_min=float(s.min()), scaling_max=float(s.max()), attempts=attempts)
        self.stats.append(stats)
        if strict and (not np.isfinite(relative) or relative>self.tol):
            raise RuntimeError(f'Current unscaled residual {relative:.6e} exceeds {self.tol:.1e}')
        result = np.zeros_like(rhs, dtype=float)
        result[ids] = x
        self.previous2, self.previous = self.previous, x
        return result
