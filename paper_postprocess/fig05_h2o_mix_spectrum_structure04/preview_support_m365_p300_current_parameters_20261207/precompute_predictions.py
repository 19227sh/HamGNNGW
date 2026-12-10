"""Compute independent predictions while target spectra finish."""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import generate_fig05_deltaE0p1 as figure

def run(s):
    energy=np.arange(figure.DISPLAY_MIN_EV,figure.DISPLAY_MAX_EV+0.5*figure.RES_EV,figure.RES_EV)
    keep=(s['energies']>=figure.STATE_MIN_EV-1e-9)&(s['energies']<=figure.STATE_MAX_EV+1e-9)
    figure.calculate_causal_spectrum(s['mu']+energy/figure.HA2EV,s['omega_imag'],s['sigma_prediction'],s['h'],s['vxc'],s['exx'],s['mu'],keep,figure.DELTA_E_EV,figure.SMOOTHNESS_ALPHA)

if __name__=='__main__':
    os.environ['FIG05_WORKERS']='3'
    systems=figure.scan_inputs.load_systems()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,[systems['n3'],systems['n4']]))
