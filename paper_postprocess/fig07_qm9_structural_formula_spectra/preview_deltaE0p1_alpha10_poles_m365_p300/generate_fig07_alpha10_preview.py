"""Run the original Figure 7 workflow with a 0.1-eV grid on [-365,300] eV.

The regularization coefficient is changed to alpha=10; the objective form is preserved.
Sparse convex QP solves avoid allocating a dense 6651-column regularizer.
The original data restoration, state selection, Green function and plot are reused.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
import sys
import time

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = ROOT.parent
SOURCE_SCRIPT = FIGURE_ROOT / 'scripts' / 'plot_figure7_causal_with_a2.py'
SOLVER_ROOT = FIGURE_ROOT.parent / 'fig03_h2o_spectra' / 'preview_deltaE0p1_poles_m500_p800'
OUT = ROOT / 'results'
POLES = np.linspace(-365., 300., 6651)
ALPHA = 10.0
DELTA = .1
POOL = None
CALLS = []


def solve_state(args):
    omega, values, cache_file = args
    path = Path(cache_file)
    if path.exists():
        data = np.load(path)
        return data['residues'], json.loads(str(data['diagnostic_json']))
    sys.path.insert(0, str(SOLVER_ROOT))
    from interior_continuation import solve_interior
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        try:
            residues, diagnostic = solve_interior(omega, values, DELTA, ALPHA, POLES)
        except RuntimeError as initial_error:
            # The objective is homogeneous: scaling the data and residues together
            # changes its magnitude, but not the minimizing physical residues.
            from efficient_continuation import context
            _, k, d, q = context(omega, DELTA, ALPHA, POLES)
            v = np.r_[values.real, .5 * values.imag]
            for scale in (10., .1, 100., .01, max(np.linalg.norm(v), 1.)):
                try:
                    scaled, diagnostic = solve_interior(omega, values / scale, DELTA, ALPHA, POLES)
                except RuntimeError:
                    continue
                residues = scaled * scale
                error = k @ residues - v
                gradient = q @ residues + k.T @ error
                kkt = max(float(max(0, -gradient.min())),
                          float(np.max(np.abs(gradient[residues > 1e-8]))) if np.any(residues > 1e-8) else 0.)
                if kkt > 1e-8:
                    continue
                roughness = float(np.linalg.norm(d @ residues))
                diagnostic.update({'nnls_residual_norm': float(np.sqrt(error @ error + ALPHA * roughness**2)),
                                   'weighted_matsubara_relative_l2': float(np.linalg.norm(error) / max(np.linalg.norm(v), 1e-30)),
                                   'active_residue_count': int(np.count_nonzero(residues > 1e-12)),
                                   'residue_sum_eV2': float(residues.sum()), 'scaled_residue_roughness': roughness,
                                   'solver_kkt_residual': kkt, 'homogeneous_data_scale': scale,
                                   'solver_raw_minimum_residue': diagnostic['solver_raw_minimum_residue'] * scale,
                                   'solver_maximum_complementarity': float(np.max(np.abs(residues * gradient))),
                                   'solver_primal_dual_gap': diagnostic['solver_primal_dual_gap'] * scale**2})
                print(f'  Recovered {path.name} with equivalent data scaling {scale}; KKT={kkt:.3g}', flush=True)
                break
            else:
                raise RuntimeError(f'{path}: {initial_error}') from initial_error
    diagnostic['elapsed_seconds'] = time.perf_counter() - start
    np.savez_compressed(path, residues=residues, diagnostic_json=json.dumps(diagnostic))
    return residues, diagnostic


def fit_label(omega, values, energy, poles, alpha):
    assert alpha == ALPHA
    np.testing.assert_array_equal(poles, POLES)
    call_id = len(CALLS)
    sid = call_id // 4 + 1
    label = ('target', 'frequency_conditioned', 'fixed_frequency', 'target_alignment')[call_id % 4]
    digest = hashlib.sha256()
    for array in (omega, values, poles, np.array([alpha, 1., .5])):
        digest.update(np.ascontiguousarray(array).tobytes())
    key = digest.hexdigest()[:24]
    folder = OUT / 'state_cache' / key
    folder.mkdir(parents=True, exist_ok=True)
    nstates = values.shape[1]
    print(f'Structure {sid}, {label}: fitting {nstates} states on {len(poles)} poles', flush=True)
    residues = np.empty((nstates, len(poles)))
    diagnostics = [None] * nstates
    futures = {POOL.submit(solve_state, (omega, values[:, s], str(folder / f'state_{s:03d}.npz'))): s for s in range(nstates)}
    for count, future in enumerate(as_completed(futures), 1):
        state = futures[future]
        residues[state], diagnostics[state] = future.result()
        if count % 10 == 0 or count == nstates:
            print(f'  Structure {sid}, {label}: {count}/{nstates} states solved', flush=True)
    real_sigma = np.empty((len(energy), nstates), dtype=complex)
    with threadpool_limits(limits=2):
        for lo in range(0, len(energy), 128):
            hi = min(lo + 128, len(energy))
            kernel = 1 / (energy[lo:hi, None] + .5j - poles[None, :])
            real_sigma[lo:hi] = kernel @ residues.T
        imaginary_sigma = (1 / (1j * omega[:, None] - poles[None, :])) @ residues.T
    assert np.all(np.isfinite(real_sigma))
    assert np.max(real_sigma.imag) <= 1e-10
    assert np.min(residues) >= 0
    assert max(d['solver_kkt_residual'] for d in diagnostics) < 1e-8
    np.savez_compressed(OUT / f'structure_{sid}_{label}_fit.npz', omega_imag_ev=omega,
                       raw_values_ev=values, z_real_ev=energy, residues=residues,
                       matsubara_fit_ev=imaginary_sigma, real_axis_ev=real_sigma, poles_ev=poles)
    CALLS.append({'structure': sid, 'label': label, 'states': nstates,
                  'frequency_count': len(omega), 'cache_key': key, 'diagnostics': diagnostics})
    return {'residues': residues, 'matsubara_fit_ev': imaginary_sigma, 'real_axis_ev': real_sigma}


def main():
    global POOL
    OUT.mkdir(parents=True, exist_ok=True)
    article = FIGURE_ROOT.parent / 'article_new_figures' / 'figure7_causal_nonnegative_spectral_fit.pdf'
    original_hash = hashlib.sha256(article.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location('original_figure7', SOURCE_SCRIPT)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.OUT = OUT
    original.OUTPUT_STEM = OUT / 'figure7_causal_d0p1eV_alpha10_poles_m365_p300_preview'
    original.causal.POLE_STEP_EV = DELTA
    original.causal.support_grid = lambda lower, upper: POLES.copy()
    original.causal.fit_label = lambda omega, values, energy, poles, alpha: fit_label(omega, values, energy, poles, ALPHA)
    original_spectrum = original.causal.spectrum_from_sigma
    spectra = []

    def checked_spectrum(*args):
        total, per_state = original_spectrum(*args)
        if not np.all(np.isfinite(total)) or np.min(total) < 0:
            raise RuntimeError('Invalid spectrum')
        spectra.append(total.copy())
        return total, per_state

    original.causal.spectrum_from_sigma = checked_spectrum
    with ProcessPoolExecutor(max_workers=8) as executor:
        POOL = executor
        original.main()
    energy = original.calc.make_frequency_grid()[1]
    np.savez_compressed(OUT / 'figure7_spectra.npz', energy_ev=energy, poles_ev=POLES,
                       **{f'structure_{i // 4 + 1}_{("target", "frequency_conditioned", "fixed_frequency", "target_alignment")[i % 4]}': s for i, s in enumerate(spectra)})
    report_path = OUT / 'summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report['parameters'].update({'support_eV': [-365, 300], 'pole_step_eV': DELTA,
                                  'pole_count': len(POLES), 'alpha': ALPHA})
    report['source_script'] = str(SOURCE_SCRIPT)
    report['solver_source'] = str(SOLVER_ROOT / 'interior_continuation.py')
    report['regularizer'] = 'alpha * sum((R[j+1]-2R[j]+R[j-1])**2), unchanged unscaled second difference'
    report['fit_diagnostics'] = CALLS
    report['original_article_pdf_sha256'] = original_hash
    report['original_article_pdf_unchanged'] = original_hash == hashlib.sha256(article.read_bytes()).hexdigest()
    report['maximum_kkt_residual'] = max(d['solver_kkt_residual'] for c in CALLS for d in c['diagnostics'])
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['original_article_pdf_unchanged']
    print(f'Completed: {len(CALLS)} batches, {sum(c["states"] for c in CALLS)} state fits; max KKT {report["maximum_kkt_residual"]:.3g}', flush=True)
    print(original.OUTPUT_STEM.with_suffix('.png'), flush=True)


if __name__ == '__main__':
    main()
