"""Portable weighted NNLS continuation and diagonal retarded spectra.

All arguments use eV. Adapted from the paper figure-source solvers. No model
weights, DFT backend, or implicit figure-specific global settings are required.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import nnls


def fit_residues(omega, sigma, poles, alpha, *, grid_normalized=False,
                 imaginary_weight=0.5, solver='clarabel'):
    """Minimize ||Re(Kr-s)||²+wI²||Im(Kr-s)||²+alpha||D2 r||², r>=0.

    If grid_normalized, replace D2 by D2/delta_E². Alpha is never silently
    converted between conventions. Clarabel uses a sparse equivalent QP;
    scipy.nnls is retained for small diagnostic grids.
    """
    omega=np.asarray(omega,dtype=float);sigma=np.asarray(sigma,dtype=complex)
    poles=np.asarray(poles,dtype=float)
    if omega.ndim!=1 or sigma.shape!=omega.shape or poles.ndim!=1 or len(poles)<3:
        raise ValueError('Expected 1D omega/sigma and at least three poles')
    if not all(np.isfinite(x).all() for x in (omega,sigma,poles)):
        raise ValueError('Inputs must be finite')
    if np.any(omega<=0) or np.any(np.diff(poles)<=0) or alpha<0 or imaginary_weight<=0:
        raise ValueError('Need positive imaginary frequencies, ordered poles and nonnegative alpha')
    n=len(poles)
    d=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)], [0,1,2],shape=(n-2,n),format='csc')
    if grid_normalized:
        delta=np.diff(poles)
        if not np.allclose(delta,delta[0]):raise ValueError('Normalized D2 requires a uniform grid')
        d=d/delta[0]**2
    kernel=1/(1j*omega[:,None]-poles)
    k=np.vstack([kernel.real,imaginary_weight*kernel.imag])
    v=np.r_[sigma.real,imaginary_weight*sigma.imag]
    if solver=='scipy':
        if n>1000:raise ValueError('Use the sparse solver for large paper grids')
        r,_=nnls(np.vstack([k,np.sqrt(alpha)*d.toarray()]),np.r_[v,np.zeros(n-2)],maxiter=100*n)
        status='scipy.nnls'
    elif solver=='clarabel':
        import clarabel
        m=len(v);q=alpha*(d.T@d)
        p=sparse.triu(sparse.block_diag([q,sparse.eye(m)],format='csc'),format='csc')
        a=sparse.bmat([[-sparse.eye(n),None],[sparse.csc_matrix(k),-sparse.eye(m)]],format='csc')
        settings=clarabel.DefaultSettings();settings.verbose=False
        settings.tol_gap_abs=1e-12;settings.tol_gap_rel=1e-12;settings.tol_feas=1e-12;settings.max_iter=200
        result=clarabel.DefaultSolver(p,np.zeros(n+m),a,np.r_[np.zeros(n),v],
            [clarabel.NonnegativeConeT(n),clarabel.ZeroConeT(m)],settings).solve()
        if str(result.status) not in ('Solved','AlmostSolved'):
            raise RuntimeError('Continuation solver failed: '+str(result.status))
        raw=np.asarray(result.x[:n])
        if not np.isfinite(raw).all() or raw.min()<-1e-8:raise RuntimeError('Invalid nonnegative solution')
        r=np.maximum(raw,0);status=str(result.status)
    else:raise ValueError('solver must be clarabel or scipy')
    error=k@r-v;gradient=k.T@error+alpha*(d.T@(d@r))
    # Projected stationarity residual includes inactive and active constraints.
    kkt=float(np.max(np.abs(r-np.maximum(r-gradient,0))))
    diag={'solver_status':status,'weighted_residual_l2':float(np.linalg.norm(error)),
          'objective':float(error@error+alpha*np.linalg.norm(d@r)**2),
          'projected_kkt_residual':kkt,'alpha':float(alpha),'grid_normalized':grid_normalized,
          'imaginary_weight':imaginary_weight}
    if not np.isfinite(kkt) or kkt>1e-6:raise RuntimeError('Continuation optimality check failed: '+str(diag))
    return r,diag


def sigma_retarded(relative_energy,poles,residues,gamma=0.5):
    """Return Sigma(E-mu+i gamma), with nonpositive imaginary part."""
    if gamma<=0:raise ValueError('gamma must be positive')
    r=np.asarray(residues)
    if np.any(r<0):raise ValueError('Residues must be nonnegative')
    return (1/(np.asarray(relative_energy)[:,None]+1j*gamma-np.asarray(poles)))@r


def diagonal_spectrum(absolute_energy,mu,static_energy,poles,residues,gamma=0.5,eta=0.2):
    """A(E)=-Im[1/(E+i eta-static-Sigma(E-mu+i gamma))]/pi.

    static_energy is diag(H_KS+Sigma_x-v_xc), in the same absolute energy zero
    as absolute_energy and mu. Returns eV^-1 for one retained KS channel.
    """
    if eta<=0:raise ValueError('eta must be positive')
    energy=np.asarray(absolute_energy)
    sig=sigma_retarded(energy-mu,poles,residues,gamma)
    return -np.imag(1/(energy+1j*eta-static_energy-sig))/np.pi
