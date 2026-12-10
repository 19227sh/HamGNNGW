from pathlib import Path
import sys,time,json
import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits
import generate_fig03_preview as f
sys.path.insert(0,str(f.SCRIPT_ROOT/'_dependencies'))
import clarabel
from efficient_continuation import context

if __name__=='__main__':
    source=np.load(f.SOURCE_PATH)
    ids=f.select_frequency_indices(len(source['omega_imag_ha']),32)
    state=2
    poles=f.continuation.pole_grid()
    omega=source['omega_imag_ha'][ids]*f.HA2EV
    sigma=source['sigma_target_ks_ha'][ids,state,state]*f.HA2EV
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        _,k,d,q=context(omega,0.1,1e-4,poles)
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
        solver=clarabel.DefaultSolver(p,np.zeros(n+m),a,np.r_[np.zeros(n),v],[clarabel.NonnegativeConeT(n),clarabel.ZeroConeT(m)],settings)
        result=solver.solve()
        x=np.maximum(np.array(result.x[:n]),0)
        grad=q@x+k.T@(k@x-v)
        kkt=max(max(0,-grad.min()),np.max(np.abs(grad[x>1e-8])))
        print('status',result.status,'KKT',kkt,'seconds',time.perf_counter()-start,flush=True)
        np.savez_compressed(f.SCRIPT_ROOT/'results'/'interior_target_state3.npz',residues=x,gradient=grad,info=str(result.status))
