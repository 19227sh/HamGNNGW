"""Compute the original NNLS objective with sparse and banded linear algebra.

Figure 3 variant: support [-500, 800] eV and step 0.1 eV.
The regularizer uses the original unscaled second differences, without
division by the pole spacing squared; alpha remains 1e-4. A coarse grid supplies only an initial active set; convergence
and final refinement use the requested full grid and original objective.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import time
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.linalg import cholesky_banded, cho_solve_banded, solve, LinAlgWarning
from scipy.ndimage import binary_dilation
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

HA2EV=27.21138602
CACHE=Path(__file__).resolve().parent/'results'/'state_cache_interior'
_contexts={}

def context(omega,delta,alpha,poles):
    key=(omega.tobytes(),float(delta),float(alpha),poles.tobytes())
    if key not in _contexts:
        n=len(poles)
        kernel=1/(1j*omega[:,None]-poles[None,:])
        k=np.vstack([kernel.real,0.5*kernel.imag])
        d=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
        q=(alpha*(d.T@d)).tocsc()
        _contexts[key]=(kernel,k,d,q)
    return _contexts[key]

def restricted(q,k,v,ids,exact=False):
    qff=q[ids,:][:,ids]
    m=len(v)
    if not exact and len(ids)<q.shape[0]-1:
        try:
            band=np.zeros((3,len(ids)))
            band[0]=qff.diagonal()
            band[1,:-1]=qff.diagonal(-1)
            band[2,:-2]=qff.diagonal(-2)
            factor=cholesky_banded(band,lower=True)
            t=cho_solve_banded((factor,True),k[:,ids].T)
            schur=np.eye(m)+k[:,ids]@t
            with warnings.catch_warnings():
                warnings.simplefilter('error',LinAlgWarning)
                z=solve(schur,v,assume_a='sym')
            return t@z
        except (np.linalg.LinAlgError,LinAlgWarning):
            pass
    ks=sp.csc_matrix(k[:,ids])
    mat=sp.bmat([[qff,ks.T],[ks,-sp.eye(m)]],format='csc')
    return spsolve(mat,np.r_[np.zeros(len(ids)),v],permc_spec='NATURAL')[:len(ids)]

def active_solve(omega,sigma,delta,alpha,poles,initial_only=False):
    kernel,k,d,q=context(omega,delta,alpha,poles)
    v=np.r_[sigma.real,0.5*sigma.imag]
    n=len(poles)
    if delta<1:
        coarse_delta=0.5 if delta<0.5 else 1.0
        coarse_alpha=alpha*delta/coarse_delta
        coarse_poles=np.linspace(poles[0],poles[-1],int(round((poles[-1]-poles[0])/coarse_delta))+1)
        if coarse_delta<1:
            coarse,_=active_solve(omega,sigma,coarse_delta,coarse_alpha,coarse_poles,initial_only=True)
        else:
            _,coarse_k,coarse_d,_=context(omega,1.0,coarse_alpha,coarse_poles)
            coarse,_=nnls(np.vstack([coarse_k,np.sqrt(coarse_alpha)*coarse_d.toarray()]),np.r_[v,np.zeros(coarse_d.shape[0])],maxiter=10000)
        free=binary_dilation(np.interp(poles,coarse_poles,coarse)>max(coarse.max()*1e-10,1e-12),iterations=12)
    else:
        free=np.ones(n,dtype=bool)
    best=n+1; remaining=3; exact_mode=True
    hessian_diagonal=q.diagonal()+np.sum(k*k,axis=0)
    for iteration in range(10000):
        ids=np.flatnonzero(free)
        x=np.zeros(n)
        x[ids]=restricted(q,k,v,ids,exact=exact_mode)
        gradient=q@x+k.T@(k@x-v)
        if not exact_mode and np.max(np.abs(gradient[free]))>1e-7:
            x[ids]=restricted(q,k,v,ids,exact=True)
            gradient=q@x+k.T@(k@x-v)
        if initial_only and x.min()>-1e-6 and gradient.min()>-1e-6 and np.max(np.abs(gradient[free]))<1e-6:
            return np.maximum(x,0),{}
        bad_free=free&(x < (-1e-10 if exact_mode else -1e-9))
        bad_fixed=(~free)&(gradient < -1e-10)
        count=np.count_nonzero(bad_free|bad_fixed)
        if iteration and iteration%500==0:
            print(f'  solver pid={os.getpid()} delta={delta}: iteration {iteration}, free={len(ids)}, violations={count}, min residue={x.min():.3g}, min gradient={gradient.min():.3g}',flush=True)
        near_optimum=(delta<1 and x.min()>-1e-8 and gradient.min()>-1e-8 and np.max(np.abs(gradient[x>1e-8]))<1e-8)
        if count==0 or near_optimum:
            # Refine on the original augmented system, independent of the
            # banded Woodbury formula used during active-set identification.
            x[ids]=restricted(q,k,v,ids,exact=True)
            gradient=q@x+k.T@(k@x-v)
            bad_free=free&(x < -1e-10)
            bad_fixed=(~free)&(gradient < -1e-10)
            count=np.count_nonzero(bad_free|bad_fixed)
            if count:
                exact_mode=True
            raw_min=float(x.min())
            clipped=np.maximum(x,0)
            grad=q@clipped+k.T@(k@clipped-v)
            kkt=max(float(max(0,-grad.min())),float(np.max(np.abs(grad[clipped>1e-8]))) if np.any(clipped>1e-8) else 0)
            if count==0 or (delta<1 and kkt<1e-8):
                x=clipped
                if not np.isfinite(kkt) or kkt>1e-7:
                    raise RuntimeError(f'KKT residual too large: {kkt}')
                error=k@x-v
                roughness=float(np.linalg.norm(d@x))
                return x,{
                    'nnls_residual_norm':float(np.sqrt(np.dot(error,error)+alpha*roughness**2)),
                    'weighted_matsubara_relative_l2':float(np.linalg.norm(error)/max(np.linalg.norm(v),1e-30)),
                    'active_residue_count':int(np.count_nonzero(x>1e-12)),
                    'residue_sum_eV2':float(np.sum(x)),
                    'scaled_residue_roughness':roughness,
                    'solver_iterations':iteration+1,
                    'solver_kkt_residual':kkt,
                    'solver_raw_minimum_residue':raw_min,
                }
        if count<best:
            best=count; remaining=3
        else:
            remaining-=1
        if remaining>=0:
            free[bad_free]=False; free[bad_fixed]=True
        else:
            negative_step=np.where(bad_free,-x,0)
            gradient_step=np.where(bad_fixed,-gradient/hessian_diagonal,0)
            idx=np.argmax(np.maximum(negative_step,gradient_step))
            free[idx]=~free[idx]
    if initial_only:
        return np.maximum(x,0),{}
    raise RuntimeError('Active-set NNLS did not converge within 10000 iterations')

def _state_job_unlocked(args):
    omega,sigma,delta,alpha,poles,energy,mu,h,vxc,exx,warm_path,state,path=args
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        from interior_continuation import solve_interior
        residues,diag=solve_interior(omega,sigma,delta,alpha,poles)
        sigma_real=np.empty(len(energy),dtype=complex)
        for lo in range(0,len(energy),256):
            hi=min(lo+256,len(energy))
            kernel=1/(energy[lo:hi,None]+0.5j-poles[None,:])
            sigma_real[lo:hi]=(kernel@residues)/HA2EV
        inverse=mu+energy/HA2EV+vxc+0.2j/HA2EV-sigma_real-h-exx
        spectrum=-np.imag(1/inverse)/(np.pi*HA2EV)
    diag={'state_one_based':int(state+1),**diag,'elapsed_seconds':time.perf_counter()-start}
    temporary=str(path)+f'.{os.getpid()}.tmp.npz'
    np.savez_compressed(temporary,spectrum=spectrum,residues=residues,diagnostic_json=json.dumps(diag))
    os.replace(temporary,path)
    return spectrum,diag

def _state_job(args):
    path=Path(args[-1])
    lock=Path(str(path)+'.lock')
    while True:
        if path.exists():
            with np.load(path) as data:
                return data['spectrum'].copy(),json.loads(str(data['diagnostic_json']))
        try:
            with lock.open('x') as handle:
                handle.write(str(os.getpid()))
            break
        except FileExistsError:
            import psutil
            try:
                pid=int(lock.read_text())
                if not psutil.pid_exists(pid):
                    lock.unlink(missing_ok=True)
            except (ValueError,FileNotFoundError):
                pass
            time.sleep(0.25)
    try:
        return _state_job_unlocked(args)
    finally:
        lock.unlink(missing_ok=True)

def calculate_causal_spectrum(omega_real_ha,omega_imag_ha,sigma_ks_ha,h_ks_ha,vxc_ks_ha,exx_ks_ha,chemical_potential_ha,keep_states,delta_e_ev,smoothness_alpha,state_indices=None):
    import hashlib
    omega=np.asarray(omega_imag_ha,dtype=float)*HA2EV
    sigma=np.asarray(sigma_ks_ha,dtype=complex)
    energy=(np.asarray(omega_real_ha)-chemical_potential_ha)*HA2EV
    keep=np.asarray(keep_states,dtype=bool)
    states=np.flatnonzero(keep) if state_indices is None else np.asarray(state_indices)[keep[state_indices]]
    poles=np.linspace(-500.0,800.0,int(round(1300.0/delta_e_ev))+1)
    digest=hashlib.sha256()
    for value in (omega,sigma,h_ks_ha,vxc_ks_ha,exx_ks_ha,energy,keep,poles,np.array([delta_e_ev,smoothness_alpha,chemical_potential_ha])):
        digest.update(np.ascontiguousarray(value).tobytes())
    # Reuse only starting coefficients; solve the expanded-grid objective anew.
    old_poles=np.linspace(-365.0,300.0,6651)
    old_digest=hashlib.sha256()
    for value in (omega,sigma,h_ks_ha,vxc_ks_ha,exx_ks_ha,energy,keep,old_poles,np.array([delta_e_ev,smoothness_alpha,chemical_potential_ha])):
        old_digest.update(np.ascontiguousarray(value).tobytes())
    warm_folder=Path(__file__).resolve().parent.parent/'preview_deltaE0p1_poles_m365_p300'/'results'/'state_cache_interior'/old_digest.hexdigest()[:20]
    folder=CACHE/digest.hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[]; outputs={}
    for state in states:
        path=folder/f'state_{state:03d}.npz'
        if path.exists():
            with np.load(path) as data:
                outputs[int(state)]=(data['spectrum'].copy(),json.loads(str(data['diagnostic_json'])))
        else:
            jobs.append((omega,sigma[:,state,state]*HA2EV,delta_e_ev,smoothness_alpha,poles,energy,float(chemical_potential_ha),h_ks_ha[state,state],vxc_ks_ha[state,state],exx_ks_ha[state,state],str(warm_folder/f'state_{state:03d}.npz'),int(state),str(path)))
    print(f'Computing {len(jobs)} states ({len(outputs)} cached), {len(poles)} poles, alpha={smoothness_alpha}',flush=True)
    if jobs:
        with ProcessPoolExecutor(max_workers=min(int(os.getenv('FIG03_WORKERS','8')),os.cpu_count() or 1)) as pool:
            for args,result in zip(jobs,pool.map(_state_job,jobs,chunksize=1)):
                outputs[args[-2]]=result
                print(f'  {len(outputs)}/{len(states)}: state {args[-2]+1}, fit error {result[1]["weighted_matsubara_relative_l2"]:.6g}, KKT {result[1]["solver_kkt_residual"]:.2g}, {result[1]["elapsed_seconds"]:.1f}s',flush=True)
    ordered=[outputs[int(state)] for state in states]
    total=np.sum([item[0] for item in ordered],axis=0)
    return total,[item[1] for item in ordered]
