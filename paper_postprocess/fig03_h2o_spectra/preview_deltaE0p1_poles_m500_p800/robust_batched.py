"""Feasible active-set refinement of the original nonnegative objective."""
import time
import numpy as np
from efficient_continuation import context, restricted

def solve_feasible(omega,sigma,delta,alpha,poles,warm=None):
    kernel,k,d,q=context(omega,delta,alpha,poles)
    v=np.r_[sigma.real,0.5*sigma.imag]
    x=np.zeros(len(poles)) if warm is None else np.maximum(np.asarray(warm,dtype=float),0).copy()
    free=x>1e-12
    x[~free]=0
    # Construct a feasible restricted starting point with simultaneous pruning.
    for startup in range(100):
        if not np.any(free):
            x[:]=0
            break
        ids=np.flatnonzero(free)
        z=np.zeros_like(x)
        z[ids]=restricted(q,k,v,ids,exact=True)
        negative=free&(z<=0)
        if not np.any(negative):
            x=z
            break
        free[negative]=False
        x[negative]=0
    iterations=0
    outer=0
    previous_objective=np.inf
    batch_size=32
    start=time.perf_counter()
    diagonal=q.diagonal()+np.sum(k*k,axis=0)
    while iterations<20000:
        # Find the least-squares optimum on the current positive face,
        # taking feasible steps and removing boundary hits as necessary.
        while np.any(free):
            iterations+=1
            ids=np.flatnonzero(free)
            z=np.zeros_like(x)
            z[ids]=restricted(q,k,v,ids,exact=True)
            negative=free&(z<=0)
            if not np.any(negative):
                x=z
                break
            ratios=x[negative]/(x[negative]-z[negative])
            step=min(1.0,float(np.min(ratios)))
            x+=step*(z-x)
            hit=negative&(x<=max(1e-13,1e-12*float(x.max())))
            if not np.any(hit):
                inds=np.flatnonzero(negative)
                hit[inds[int(np.argmin(ratios))]]=True
            x[hit]=0
            free[hit]=False
            x=np.maximum(x,0)
            if iterations%250==0:
                print(f'  feasible NNLS: {iterations} solves, free={free.sum()}, {time.perf_counter()-start:.1f}s',flush=True)
        gradient=q@x+k.T@(k@x-v)
        kkt=max(float(max(0,-gradient.min())),float(np.max(np.abs(gradient[x>1e-8]))) if np.any(x>1e-8) else 0)
        if kkt<1e-8:
            error=k@x-v
            roughness=float(np.linalg.norm(d@x))
            return x,dict(nnls_residual_norm=float(np.sqrt(error@error+alpha*roughness**2)),weighted_matsubara_relative_l2=float(np.linalg.norm(error)/max(np.linalg.norm(v),1e-30)),active_residue_count=int(np.count_nonzero(x>1e-12)),residue_sum_eV2=float(x.sum()),scaled_residue_roughness=roughness,solver_iterations=iterations,solver_kkt_residual=kkt,solver_raw_minimum_residue=float(x.min()),solver='feasible active set, exact sparse restricted solves')
        candidates=np.flatnonzero((~free)&(gradient < -1e-11))
        if len(candidates)==0:
            raise RuntimeError(f'Feasible solver stalled at KKT {kkt}')
        error=k@x-v
        objective=float(error@error+alpha*np.linalg.norm(d@x)**2)
        if previous_objective-objective < 1e-14*max(1.0,previous_objective) and np.isfinite(previous_objective):
            batch_size=1
        else:
            batch_size=32
        previous_objective=objective
        score=-gradient[candidates]/np.sqrt(diagonal[candidates])
        count=min(batch_size,len(candidates))
        selected=candidates[np.argsort(score)[-count:]]
        free[selected]=True
        outer+=1
        if outer%50==0:
            print(f'  batched NNLS: {iterations} solves, free={free.sum()}, KKT={kkt:.3g}, {time.perf_counter()-start:.1f}s',flush=True)
    raise RuntimeError('Feasible active-set iteration limit')
