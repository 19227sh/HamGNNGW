from pathlib import Path
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
import generate_fig03_preview as f
from robust_batched import solve_feasible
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
        x,diag=solve_feasible(omega,sigma,0.1,1e-4,poles,warm)
    print(diag,'seconds',time.perf_counter()-start,flush=True)
    np.savez_compressed(f.SCRIPT_ROOT/'results'/'batched_target_state3.npz',residues=x,diagnostic_json=json.dumps(diag))
