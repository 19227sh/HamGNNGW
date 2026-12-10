"""Compare alpha=10,100,1000 using the same Figure 7 imaginary-axis inputs.

Reuse the saved, restored KS diagonals from the alpha=10 calculation, all states,
and the exact same nonnegative-residue objective, support, and broadenings.
Real-axis agreement is descriptive; it does not establish physical accuracy.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
import sys

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FIGROOT = ROOT.parent
BASE = FIGROOT / 'preview_deltaE0p1_alpha10_poles_m365_p300'
OUT = ROOT / 'results'
LABELS = ('target', 'frequency_conditioned', 'fixed_frequency')
ALPHAS = (10, 100, 1000)
POLES = np.linspace(-365., 300., 6651)
sys.path.insert(0, str(BASE))


def solve_one(alpha, omega, values, path):
    import generate_fig07_alpha10_preview as solver
    solver.ALPHA = float(alpha)
    return solver.solve_state((omega, values, path))


def load_reader():
    path = FIGROOT / 'scripts' / 'static_reader.py'
    spec = importlib.util.spec_from_file_location('fig7_static_reader', path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def spectrum_from_residues(reader, sid, data, residues):
    structure = FIGROOT / 'data' / 'reference_ac_compare4' / 'structures' / f'structure_{sid}'
    _, _, mu, h, vxc, exx = reader.load_static_matrices(structure)
    keep, _ = reader.state_mask(h, mu)
    ids = np.flatnonzero(keep)
    assert len(ids) == len(residues)
    energy = np.load(BASE / 'results' / 'figure7_spectra.npz')['energy_ev']
    np.testing.assert_allclose(data['z_real_ev'], energy - mu * reader.HA2EV, atol=1e-12)
    per_state = np.empty((len(energy), len(ids)))
    with threadpool_limits(limits=2):
        for lo in range(0, len(energy), 128):
            hi = min(lo + 128, len(energy))
            kernel = 1 / (data['z_real_ev'][lo:hi, None] + .5j - POLES[None, :])
            sigma = kernel @ residues.T
            assert np.max(sigma.imag) <= 1e-10
            inv = (energy[lo:hi, None] / reader.HA2EV + np.diag(vxc)[ids] + .2j / reader.HA2EV
                   - sigma / reader.HA2EV - np.diag(h)[ids] - np.diag(exx)[ids])
            per_state[lo:hi] = -np.imag(1 / inv) / (np.pi * reader.HA2EV)
    total = per_state.sum(axis=1)
    assert np.all(np.isfinite(total)) and total.min() >= 0
    return total


def compare_metrics(curves, energy):
    windows = {'full': (-35, 35), 'positive': (0, 35), 'high_energy': (15, 35),
               'far_high_energy': (20, 35), 'negative': (-35, 0)}
    report = {}
    for alpha in ALPHAS:
        report[str(alpha)] = {}
        for name, (lo, hi) in windows.items():
            mask = (energy >= lo) & (energy <= hi)
            report[str(alpha)][name] = {}
            for label in LABELS[1:]:
                differences = []
                references = []
                per_structure = []
                for sid in range(1, 5):
                    target = curves[alpha][sid]['target'][mask]
                    prediction = curves[alpha][sid][label][mask]
                    differences.append(prediction - target)
                    references.append(target)
                    per_structure.append({'structure': sid, 'mae': float(np.mean(np.abs(prediction-target))),
                                          'relative_l2': float(np.linalg.norm(prediction-target)/np.linalg.norm(target))})
                diff = np.concatenate(differences)
                ref = np.concatenate(references)
                report[str(alpha)][name][label] = {'pooled_relative_l2': float(np.linalg.norm(diff)/np.linalg.norm(ref)),
                                                   'pooled_mae': float(np.mean(np.abs(diff))),
                                                   'per_structure': per_structure}
    return report


def draw_figures(curves, energy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'target': '#7ACCB5', 'frequency_conditioned': '#f58518', 'fixed_frequency': '#4c78a8'}
    names = {'target': r'$GW$ target', 'frequency_conditioned': 'Frequency-conditioned', 'fixed_frequency': 'Fixed-frequency'}
    titles = {1: r'(a) $(\mathrm{CH_3})_2\mathrm{CHOH}$', 2: r'(b) $\mathrm{CH_3CH_2CHO}$',
              3: r'(c) $\mathrm{CH_3CH_2CH_2OH}$', 4: r'(d) $\mathrm{CH_3CH_2OCH_3}$'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                         'axes.linewidth': .8, 'pdf.fonttype': 42})
    def plot(ax, sid, alpha):
        for label in LABELS:
            ax.plot(energy, curves[alpha][sid][label], color=colors[label], label=names[label],
                    lw=2 if label == 'target' else 1, ls='--' if label == 'fixed_frequency' else '-')
    for alpha in ALPHAS[1:]:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), dpi=300, sharex=True, sharey=True)
        for ax, sid in zip(axes.flat, range(1, 5)):
            plot(ax, sid, alpha)
            ax.set_xlim(-35, 35)
            ax.text(.02, .985, titles[sid], transform=ax.transAxes, va='top',
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8, 'pad': 1.5})
        for ax in axes[:, 0]: ax.set_ylabel(r'$A(\omega-\mu)$ (eV$^{-1}$)')
        for ax in axes[1]: ax.set_xlabel(r'$\omega-\mu$ (eV)')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .955), ncol=3, frameon=False)
        fig.subplots_adjust(left=.1, right=.98, bottom=.1, top=.88, wspace=0, hspace=0)
        stem = OUT / f'figure7_d0p1eV_alpha{alpha}_poles_m365_p300'
        fig.savefig(stem.with_suffix('.png'), dpi=300)
        fig.savefig(stem.with_suffix('.pdf'))
        plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(12, 10), dpi=180, sharex=True, sharey='row')
    high = (energy >= 15) & (energy <= 35)
    for i, sid in enumerate(range(1, 5)):
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i, j]
            plot(ax, sid, alpha)
            ymax = max(curves[a][sid][label][high].max() for a in ALPHAS for label in LABELS)
            ax.set(xlim=(15, 35), ylim=(0, ymax * 1.13))
            ax.set_xticks([15, 20, 25, 30, 35])
            if i == 0: ax.set_title(rf'$\alpha={alpha}$', fontsize=14, pad=10)
            if j == 0:
                ax.set_ylabel(r'$A$ (eV$^{-1}$)')
                ax.set_title(titles[sid], loc='left', fontsize=10, pad=10)
            if i == 3: ax.set_xlabel(r'$\omega-\mu$ (eV)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .965), pad=1.1, h_pad=1.0, w_pad=.6)
    stem = OUT / 'figure7_high_energy_alpha10_100_1000_comparison'
    fig.savefig(stem.with_suffix('.png'), dpi=180)
    fig.savefig(stem.with_suffix('.pdf'))
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = load_reader()
    article = FIGROOT.parent / 'article_new_figures' / 'figure7_causal_nonnegative_spectral_fit.pdf'
    article_hash = hashlib.sha256(article.read_bytes()).hexdigest()
    baseline = np.load(BASE / 'results' / 'figure7_spectra.npz')
    energy = baseline['energy_ev']
    curves = {10: {sid: {label: baseline[f'structure_{sid}_{label}'] for label in LABELS} for sid in range(1,5)}}
    diagnostics = []
    # Verify reconstruction against all twelve existing alpha=10 spectra first.
    for sid in range(1, 5):
        for label in LABELS:
            data = np.load(BASE / 'results' / f'structure_{sid}_{label}_fit.npz')
            actual = spectrum_from_residues(reader, sid, data, data['residues'])
            np.testing.assert_allclose(actual, curves[10][sid][label], rtol=1e-10, atol=1e-11)
    print('All 12 baseline spectra reproduced from cached inputs.', flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for alpha in ALPHAS[1:]:
            curves[alpha] = {}
            for sid in range(1, 5):
                curves[alpha][sid] = {}
                for label in LABELS:
                    data = np.load(BASE / 'results' / f'structure_{sid}_{label}_fit.npz')
                    omega, values = data['omega_imag_ev'], data['raw_values_ev']
                    digest = hashlib.sha256()
                    for a in (omega, values, POLES, np.array([alpha, 1., .5])):
                        digest.update(np.ascontiguousarray(a).tobytes())
                    folder = OUT / 'state_cache' / digest.hexdigest()[:24]
                    folder.mkdir(parents=True, exist_ok=True)
                    n = values.shape[1]
                    residues = np.empty((n, len(POLES)))
                    ds = [None]*n
                    print(f'alpha={alpha}, structure={sid}, {label}: {n} states', flush=True)
                    futures = {pool.submit(solve_one, alpha, omega, values[:,s], str(folder/f'state_{s:03d}.npz')):s for s in range(n)}
                    for count, future in enumerate(as_completed(futures), 1):
                        s = futures[future]
                        residues[s], ds[s] = future.result()
                        if count % 20 == 0 or count == n:
                            print(f'  alpha={alpha}, structure={sid}, {label}: {count}/{n}', flush=True)
                    assert max(d['solver_kkt_residual'] for d in ds) < 1e-8
                    spectrum = spectrum_from_residues(reader, sid, data, residues)
                    curves[alpha][sid][label] = spectrum
                    np.savez_compressed(OUT/f'alpha{alpha}_structure{sid}_{label}.npz', residues=residues,
                                        spectrum=spectrum, energy_ev=energy, poles_ev=POLES)
                    diagnostics.append({'alpha':alpha,'structure':sid,'label':label,'input_sha256':digest.hexdigest(),
                                        'diagnostics':ds})
            np.savez_compressed(OUT/f'alpha{alpha}_spectra.npz', energy_ev=energy, poles_ev=POLES,
                               **{f'structure_{sid}_{label}':curves[alpha][sid][label] for sid in range(1,5) for label in LABELS})
            current = compare_metrics({a:curves[a] for a in ALPHAS if a in curves}, energy) if alpha==ALPHAS[-1] else None
            print(f'alpha={alpha} complete', flush=True)
    metrics = compare_metrics(curves, energy)
    report = {'parameters':{'pole_step_eV':.1,'support_eV':[-365,300],'gamma_eV':.5,'eta_eV':.2,'alphas':list(ALPHAS)},
              'window_definitions_eV':{'full':[-35,35],'high_energy':[15,35],'far_high_energy':[20,35]},
              'metrics':metrics,'fit_batches':diagnostics,
              'max_kkt_residual':max(d['solver_kkt_residual'] for c in diagnostics for d in c['diagnostics']),
              'baseline_reconstruction_check':'All twelve alpha=10 spectra reproduced to rtol=1e-10, atol=1e-11.',
              'interpretation':'Target and predictions are independently continued at each alpha. Agreement alone does not establish true spectral accuracy.',
              'article_pdf_unchanged':article_hash==hashlib.sha256(article.read_bytes()).hexdigest()}
    assert report['article_pdf_unchanged']
    (OUT/'alpha_scan_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    draw_figures(curves, energy)
    for alpha in ALPHAS:
        print(json.dumps({'alpha':alpha,'high_energy':metrics[str(alpha)]['high_energy'], 'full':metrics[str(alpha)]['full']}),flush=True)
    print(f'Finished: max KKT={report["max_kkt_residual"]:.3g}; saved plots to {OUT}', flush=True)


if __name__ == '__main__':
    main()
