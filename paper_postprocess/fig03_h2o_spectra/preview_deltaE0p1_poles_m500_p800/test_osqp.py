from pathlib import Path
import json,time
import numpy as np
import scipy.sparse as sp
import osqp
from threadpoolctl import threadpool_limits
import generate_fig03_preview as f
from efficient_continuation import context

if __name__=='__main__':
    source=np.load(f.SOURCE_PATH)
    ids=f.select_frequency_indices(len(source['omega_imag_ha']),32)
    state=2
    previous=f.SCRIPT_ROOT.parent/'preview_deltaE0p1_poles_m365_p300'
    old=np.load(previous/'results'/'state_cache'/'66410bdcb5a732663660'/f'state_{state:03d}.npz')['residues']
    poles=f.continuation.pole_grid()
    warm=np.interp(poles,np.linspace(-365,300,6651),old,left=0,right=0)
    omega=source['omega_imag_ha'][ids]*f.HA2EV
    sigma=source['sigma_target_ks_ha'][ids,state,state]*f.HA2EV
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        _,k,d,q=context(omega,0.1,1e-4,poles)
        v=np.r_[sigma.real,0.5*sigma.imag]
        n=len(poles); m=len(v)
        p=sp.block_diag([q,sp.eye(m)],format='csc')
        a=sp.bmat([[sp.eye(n),None],[sp.csc_matrix(k),-sp.eye(m)]],format='csc')
        solver=osqp.OSQP()
        solver.setup(P=p,q=np.zeros(n+m),A=a,l=np.r_[np.zeros(n),v],u=np.r_[np.full(n,np.inf),v],verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=20000,polishing=True,adaptive_rho=True)
        solver.warm_start(x=np.r_[warm,k@warm-v])
        result=solver.solve()
        print(result.info,flush=True)
        x=np.maximum(result.x[:n],0)
        grad=q@x+k.T@(k@x-v)
        kkt=max(max(0,-grad.min()),np.max(np.abs(grad[x>1e-8])))
        print('KKT',kkt,'positive',np.count_nonzero(x>1e-8),'seconds',time.perf_counter()-start,flush=True)
        np.savez_compressed(f.SCRIPT_ROOT/'results'/'osqp_target_state3.npz',residues=x,gradient=grad)
