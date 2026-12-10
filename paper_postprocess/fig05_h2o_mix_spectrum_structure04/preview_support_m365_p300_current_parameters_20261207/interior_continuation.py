"""Sparse convex QP formulation of the original weighted, unscaled NNLS.

With y=K R-v, minimize (alpha*||D2 R||^2+||y||^2)/2 subject
R>=0 and K R-y=v. This is exactly the original NNLS objective.
"""
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
import clarabel


def solve_interior(omega,sigma,delta,alpha,poles):
    from efficient_continuation import context
    _,k,d,q=context(omega,delta,alpha,poles)
    v=np.r_[sigma.real,0.5*sigma.imag]
    n=len(poles);m=len(v)
    p=sp.triu(sp.block_diag([q,sp.eye(m)],format='csc'),format='csc')
    a=sp.bmat([[-sp.eye(n),None],[sp.csc_matrix(k),-sp.eye(m)]],format='csc')
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.tol_gap_abs=1e-18
    settings.tol_gap_rel=1e-17
    settings.tol_feas=1e-13
    settings.max_iter=200
    settings.static_regularization_constant=1e-12
    settings.iterative_refinement_abstol=1e-13
    settings.iterative_refinement_reltol=1e-13
    solver=clarabel.DefaultSolver(p,np.zeros(n+m),a,np.r_[np.zeros(n),v],
        [clarabel.NonnegativeConeT(n),clarabel.ZeroConeT(m)],settings)
    result=solver.solve()
    raw=np.asarray(result.x[:n],dtype=float)
    if not np.all(np.isfinite(raw)) or raw.min() < -1e-10:
        raise RuntimeError(f'Invalid QP coefficients: {result.status}')
    x=np.maximum(raw,0)
    gradient=q@x+k.T@(k@x-v)
    kkt=max(float(max(0,-gradient.min())),float(np.max(np.abs(gradient[x>1e-8]))) if np.any(x>1e-8) else 0)
    if not np.isfinite(kkt) or kkt>1e-8:
        raise RuntimeError(f'QP optimality check failed: {result.status}, KKT={kkt}')
    error=k@x-v
    roughness=float(np.linalg.norm(d@x))
    return x,{
        'nnls_residual_norm':float(np.sqrt(error@error+alpha*roughness**2)),
        'weighted_matsubara_relative_l2':float(np.linalg.norm(error)/max(np.linalg.norm(v),1e-30)),
        'active_residue_count':int(np.count_nonzero(x>1e-12)),
        'residue_sum_eV2':float(x.sum()),
        'scaled_residue_roughness':roughness,
        'solver_iterations':int(result.iterations),
        'solver_kkt_residual':kkt,
        'solver_raw_minimum_residue':float(raw.min()),
        'solver_maximum_complementarity':float(np.max(np.abs(x*gradient))),
        'solver':'Clarabel 0.11.1, equivalent sparse convex QP',
        'solver_status':str(result.status),
        'solver_primal_dual_gap':float(abs(result.obj_val-result.obj_val_dual)),
    }
