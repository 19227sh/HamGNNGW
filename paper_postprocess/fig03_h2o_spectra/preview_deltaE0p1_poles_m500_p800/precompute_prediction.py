"""Precompute prediction states into the generator's shared parameter-keyed cache."""
import generate_fig03_preview as figure
import numpy as np

if __name__ == '__main__':
    source=np.load(figure.SOURCE_PATH)
    mu=float(source['chemical_potential_ha'])
    indices=figure.select_frequency_indices(len(source['omega_imag_ha']),32)
    omega=np.arange(figure.XMIN_EV/figure.HA2EV,figure.XMAX_EV/figure.HA2EV,figure.ENERGY_STEP_EV/figure.HA2EV)
    keep,_=figure.state_mask(source['h_ks_ha'],mu)
    figure.calculate_partial_spectrum(omega,source['omega_imag_ha'][indices],source['sigma_prediction_ks_ha'][indices],source['h_ks_ha'],source['vxc_ks_ha'],source['exx_ks_ha'],mu,keep)
    print('Prediction states ready',flush=True)
