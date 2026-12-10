"""Evaluate cached optimal residues on the full figure grid and compare settings."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import generate_fig03_preview as f

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'right_peak_diagnosis'


def evaluate_cached(name, delta, energy, source, keep):
    states = np.flatnonzero(keep)
    pairs = [(label, int(state)) for label in ('target', 'prediction') for state in states]
    cache = [np.load(OUT / name / f'{label}_state_{state:03d}.npz') for label, state in pairs]
    residues = np.column_stack([d['residues'] for d in cache])
    assert np.all(np.isfinite(residues)) and np.min(residues) >= -1e-10
    poles = np.linspace(-500, 800, int(round(1300 / delta)) + 1)
    mu = float(source['chemical_potential_ha'])
    h = np.array([source['h_ks_ha'][s, s] for _, s in pairs])
    vxc = np.array([source['vxc_ks_ha'][s, s] for _, s in pairs])
    exx = np.array([source['exx_ks_ha'][s, s] for _, s in pairs])
    spectra = np.empty((len(energy), len(pairs)))
    with threadpool_limits(limits=2):
        for lo in range(0, len(energy), 128):
            hi = min(lo + 128, len(energy))
            sigma = (1 / (energy[lo:hi, None] + 0.5j - poles[None, :])) @ residues
            inverse = mu + energy[lo:hi, None] / f.HA2EV + vxc + 0.2j / f.HA2EV - sigma / f.HA2EV - h - exx
            spectra[lo:hi] = -np.imag(1 / inverse) / (np.pi * f.HA2EV)
    assert np.all(np.isfinite(spectra)) and np.min(spectra) >= 0
    n = len(states)
    curves = {'target': spectra[:, :n].sum(axis=1), 'prediction': spectra[:, n:].sum(axis=1)}
    small = np.load(OUT / 'right_peak_curves.npz')
    window = (energy >= 21) & (energy <= 28)
    for label in curves:
        np.testing.assert_allclose(curves[label][window], small[f'{name}_{label}'], rtol=1e-10, atol=1e-11)
    return curves


def metrics(curves, mask):
    target, prediction = curves['target'][mask], curves['prediction'][mask]
    return {'relative_l2_target_prediction': float(np.linalg.norm(target - prediction) / np.linalg.norm(target)),
            'target_max': float(target.max()), 'prediction_max': float(prediction.max())}


def main():
    full = np.load(f.OUTPUT_STEM.with_suffix('.npz'))
    energy = full['energy_ev']
    source = np.load(f.SOURCE_PATH)
    keep, _ = f.state_mask(source['h_ks_ha'], float(source['chemical_potential_ha']))
    cases = {'d1_alpha1e-4': evaluate_cached('d1_alpha1e-4', 1, energy, source, keep),
             'd0p1_alpha1e-4': {s: full[s] for s in ('target', 'prediction')},
             'd0p1_alpha10': evaluate_cached('d0p1_alpha10', .1, energy, source, keep)}
    visible = (energy >= -40) & (energy <= 35)
    windows = {'full_visible': visible, 'occupied': visible & (energy <= 0),
               'unoccupied_before_right_peak': (energy > 0) & (energy < 21),
               'right_peak': (energy >= 21) & (energy <= 28)}
    report = {'pole_support_eV': [-500, 800], 'gamma_eV': .5, 'eta_eV': .2,
              'frequency_count': 32, 'note': 'Alpha=10 is a grid-scaling diagnostic, not an optimal-alpha selection.',
              'metrics': {name: {w: metrics(c, mask) for w, mask in windows.items()} for name, c in cases.items()}}
    (OUT / 'alpha10_full_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(OUT / 'alpha10_full_comparison.npz', energy_ev=energy,
                       **{f'{name}_{s}': c[s] for name, c in cases.items() for s in c})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18, 'axes.labelsize': 22,
                         'legend.fontsize': 16, 'axes.linewidth': 1.5, 'pdf.fonttype': 42})
    c = cases['d0p1_alpha10']
    fig, ax = plt.subplots(figsize=(8, 6), dpi=220)
    ax.plot(energy, c['target'], color=f.TARGET_COLOR, alpha=f.TARGET_ALPHA, lw=3.5, label='Target')
    ax.plot(energy, c['prediction'], color=f.PREDICTION_COLOR, lw=2, label='Prediction')
    ax.set(xlim=(-40, 35), ylim=(0, 1.1 * max(c[s][visible].max() for s in c)),
           xlabel=r'$\omega-\mu$ (eV)', ylabel=r'$A(\omega-\mu)$ (eV$^{-1}$)')
    ax.set_xticks([-40, -20, 0, 20])
    ax.legend(loc='upper left', frameon=True, handlelength=2.3)
    fig.tight_layout(pad=.8)
    stem = OUT / 'fig03_h2o_d0p1eV_alpha10_preview'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.png'), dpi=220)
    plt.close(fig)
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'legend.fontsize': 11})
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.3), dpi=180)
    titles = [r'$\Delta E=1$ eV, $\alpha=10^{-4}$', r'$\Delta E=0.1$ eV, $\alpha=10^{-4}$',
              r'$\Delta E=0.1$ eV, $\alpha=10$']
    ymax = 1.08 * max(c[s][visible].max() for c in cases.values() for s in c)
    for j, ((name, c), title) in enumerate(zip(cases.items(), titles)):
        for i in range(2):
            ax = axes[i, j]
            for label, color in [('target', f.TARGET_COLOR), ('prediction', f.PREDICTION_COLOR)]:
                ax.plot(energy, c[label], color=color, lw=2, label=label.capitalize())
            ax.set(xlim=((-40, 35) if i == 0 else (21, 28)), ylim=((0, ymax) if i == 0 else (0, .75)),
                   xlabel=r'$\omega-\mu$ (eV)')
            if j == 0: ax.set_ylabel(r'$A(\omega-\mu)$ (eV$^{-1}$)')
            if i == 0: ax.set_title(title, pad=12)
        axes[0, j].legend(loc='upper left')
    fig.tight_layout(pad=1.2)
    stem = OUT / 'fig03_alpha10_comparison'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.png'), dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)
    print('Saved alpha=10 full spectrum and three-setting comparison.', flush=True)


if __name__ == '__main__':
    main()
