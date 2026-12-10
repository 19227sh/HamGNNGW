"""Uniform 15-structure comparison using recovered original fixed predictions.

Reuses validated target/conditioned fits and the five unchanged fixed fits.
All remaining fixed fits are computed at exactly the same parameters.
Writes only this result directory; does not replace manuscript assets.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PREVIOUS = ROOT / 'recompute_d0p1_support_m365_p300'
FIXED = ROOT / 'data' / 'fixed_frequency_matrices_uniform15_20261207'
SOURCE = PREVIOUS / 'recompute_frontier.py'
spec = importlib.util.spec_from_file_location('previous_frontier', SOURCE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
METRICS = ('homo','lumo','gap')
LABELS = ('target','frequency_conditioned','fixed_frequency')

def solve(args):
    residues, diagnostic = core.solve_one(args)
    omega, values, _ = args
    assert residues.shape == core.POLES.shape and np.isfinite(residues).all()
    assert np.min(residues) >= 0
    kernel = 1. / (1j * omega[:,None] - core.POLES[None,:])
    error = kernel @ residues - values
    gradient = kernel.real.T @ error.real + .25 * kernel.imag.T @ error.imag
    roughness = np.diff(residues,n=2)
    gradient[:-2] += core.RAW_ALPHA * roughness
    gradient[1:-1] -= 2 * core.RAW_ALPHA * roughness
    gradient[2:] += core.RAW_ALPHA * roughness
    verified_kkt = max(float(max(0,-gradient.min())),
                       float(np.max(np.abs(gradient[residues > 1e-8]))) if np.any(residues > 1e-8) else 0.)
    assert verified_kkt < 1e-8, (args[-1],verified_kkt)
    diagnostic = dict(diagnostic, independently_verified_kkt=verified_kkt)
    digest=hashlib.sha256()
    for a in (omega, values, core.POLES, np.array([core.RAW_ALPHA,1.,.5])):
        digest.update(np.ascontiguousarray(a).tobytes())
    diagnostic['verified_input_parameter_sha256']=digest.hexdigest()
    return residues, diagnostic

def main():
    for folder in ('inputs','state_cache'):
        (OUT/folder).mkdir(exist_ok=True)
    original = core.load_original()
    previous_summary = json.loads((PREVIOUS/'summary.json').read_text())
    parameters = previous_summary['parameters']
    assert parameters['support_eV'] == [-365,300]
    assert parameters['pole_step_eV'] == core.DELTA == .1
    assert parameters['pole_count'] == len(core.POLES) == 6651
    assert parameters['normalized_alpha'] == core.NORMALIZED_ALPHA == .01
    assert np.isclose(parameters['equivalent_unscaled_alpha'],core.RAW_ALPHA)
    assert parameters['real_weight'] == 1. and parameters['imag_weight'] == .5
    assert parameters['self_energy_broadening_eV'] == .5 and parameters['frequency_count'] == 32
    for source in json.loads((PREVIOUS/'input_sources.json').read_text()):
        raw=str(source.get('relative_path') or source['path']).replace('\\','/')
        p=Path(raw)
        if 'figure_sources_new/' in raw and not p.exists():
            p=ROOT.parent/raw.split('figure_sources_new/',1)[1]
        elif not p.is_absolute():
            p=ROOT.parent/p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == source['sha256'], p
    print('PARAMETERS_AND_PREVIOUS_INPUT_HASHES_VERIFIED',flush=True)
    evidence = json.loads((FIXED/'manifest.json').read_text())
    assert sorted(r['structure_id'] for r in evidence['records']) == original.SIDS
    assert all(r['target_restored_max_difference_ha'] < 1e-7 for r in evidence['records'])
    inputs = {}
    projections = []
    reference={int(r['structure_id']):r for r in csv.DictReader(original.REFERENCE.open(encoding='utf-8-sig'))}
    historical_checks=[]
    with threadpool_limits(limits=1):
        for sid,gid in zip(original.SIDS,original.GIDS):
            with np.load(PREVIOUS/'inputs'/f'structure_{sid}.npz') as z:
                data = {k:z[k] for k in z.files}
            static = original.STATIC / f'structure_{gid}'
            with np.load(FIXED/f'layout_{gid}_real.npz') as z:
                graph = {k:z[k] for k in z.files}
            with np.load(FIXED/f'layout_{gid}_imag.npz') as z:
                for k,v in graph.items():
                    np.testing.assert_array_equal(v,z[k])
            lower,upper = original.utils.read_aims_state_limits(static/'job.log')
            c = original.read_csc(static/'matrix_data/C_spin_01_kpt_000001.csc')
            frontier_c = c[:,lower+data['frontier_indices']]
            real = np.load(FIXED/f'structure_{sid}_prediction_real_blocks.npy')
            imag = np.load(FIXED/f'structure_{sid}_prediction_imag_blocks.npy')
            assert real.shape == imag.shape and real.shape[0] == 32
            projected = []
            for f in range(32):
                matrix = original.restore(graph,real[f]+1j*imag[f],static/'basis-indices.out')
                diagonal = np.sum(frontier_c.conj()*(matrix@frontier_c),axis=0)
                if f == 0:
                    full = c.conj().T@matrix@c
                    np.testing.assert_allclose(diagonal,np.diag(full)[lower+data['frontier_indices']],rtol=1e-10,atol=1e-11)
                projected.append(diagonal)
            projected = np.asarray(projected)*original.HA2EV
            previous_diff = None
            if 'sigma_fixed_frequency_ev' in data:
                previous_diff = float(np.max(np.abs(projected-data['sigma_fixed_frequency_ev'])))
                np.testing.assert_allclose(projected,data['sigma_fixed_frequency_ev'],rtol=1e-12,atol=1e-12)
            data['sigma_fixed_frequency_ev'] = projected
            if sid not in original.ADDED_SIDS:
                original.POLE_STEP_EV=4.
                fit,evaluate=original.fit_residues(data['omega_ev'])
                for i,metric in enumerate(('homo','lumo')):
                    old_qp,converged=original.solve_qp(fit,evaluate,data['omega_ev'],projected[:,i]/original.HA2EV,
                        float(data['mu_ev'])/original.HA2EV,0.,data['ks_ev'][i]/original.HA2EV,
                        (data['static_ev'][i]-data['ks_ev'][i])/original.HA2EV)
                    difference=old_qp-float(reference[sid][f'{metric}_fixed_frequency_qp_ev'])
                    historical_checks.append({'structure_id':sid,'metric':metric,'old_protocol_qp_ev':old_qp,
                                              'archived_qp_ev':float(reference[sid][f'{metric}_fixed_frequency_qp_ev']),
                                              'difference_ev':difference,'converged':bool(converged)})
                    print('HISTORICAL_CHECK',sid,metric,difference,flush=True)
                    assert converged and abs(difference)<1e-4, (sid,metric,difference)
            np.savez_compressed(OUT/'inputs'/f'structure_{sid}.npz',**data)
            inputs[sid] = data
            projections.append({'structure_id':sid,'existing_fixed_projection_difference_ev':previous_diff})
            print('PREPARED',sid,flush=True)
    # Identical inputs, solver and parameters justify retaining these fits.
    for p in (PREVIOUS/'state_cache').glob('*.npz'):
        if not (OUT/'state_cache'/p.name).exists():
            shutil.copy2(p,OUT/'state_cache'/p.name)
    jobs = {}
    for sid,data in inputs.items():
        for label in LABELS:
            for i,metric in enumerate(('homo','lumo')):
                cache = OUT/'state_cache'/f'structure_{sid}_{label}_{metric}.npz'
                jobs[sid,label,metric] = (data['omega_ev'],data[f'sigma_{label}_ev'][:,i],str(cache))
    solutions = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(solve,args):key for key,args in jobs.items()}
        for count,future in enumerate(as_completed(futures),1):
            key = futures[future]
            solutions[key] = future.result()
            print('SOLVED',count,'/',len(jobs),key,flush=True)
    rows=[]
    details=[]
    for sid,data in inputs.items():
        qp={}
        for label in LABELS:
            qp[label]={}
            for i,metric in enumerate(('homo','lumo')):
                residues,diagnostic=solutions[sid,label,metric]
                assert diagnostic['solver_kkt_residual'] < 1e-8
                energy,iterations,residual=core.iterate_qp(residues,float(data['mu_ev']),data['ks_ev'][i],data['static_ev'][i])
                qp[label][metric]=energy
                details.append({'structure':sid,'model':label,'metric':metric,'energy_ev':energy,
                                'iterations':iterations,'fixed_point_residual_ev':residual,'fit_diagnostics':diagnostic})
            qp[label]['gap']=qp[label]['lumo']-qp[label]['homo']
        native={'homo':float(data['native_qp_ev'][0]),'lumo':float(data['native_qp_ev'][1]),'gap':float(np.diff(data['native_qp_ev'])[0])}
        row={'structure_id':sid}
        for metric in METRICS:
            for label in ('frequency_conditioned','fixed_frequency'):
                row[f'{metric}_{label}_abs_error_ev']=abs(qp[label][metric]-qp['target'][metric])
            row[f'{metric}_target_vs_native_abs_error_ev']=abs(qp['target'][metric]-native[metric])
            for label in LABELS:
                row[f'{metric}_{label}_qp_ev']=qp[label][metric]
            row[f'{metric}_native_qp_ev']=native[metric]
        row['fixed_frequency_source']='recomputed_uniform_d0p1'
        rows.append(row)
    methods=('frequency_conditioned','fixed_frequency')
    means={m:{label:float(np.mean([r[f'{m}_{label}_abs_error_ev'] for r in rows])) for label in methods} for m in METRICS}
    wins={m:int(sum(r[f'{m}_frequency_conditioned_abs_error_ev']<r[f'{m}_fixed_frequency_abs_error_ev'] for r in rows)) for m in METRICS}
    wins['mean_three']=int(sum(sum(r[f'{m}_frequency_conditioned_abs_error_ev'] for m in METRICS)<sum(r[f'{m}_fixed_frequency_abs_error_ev'] for m in METRICS) for r in rows))
    old_summary=json.loads((PREVIOUS/'summary.json').read_text())
    old_rows={int(r['structure_id']):r for r in csv.DictReader((PREVIOUS/'metrics.csv').open(encoding='utf-8-sig'))}
    changes=[]
    for r in rows:
        sid=r['structure_id']
        for m in METRICS:
            # Target and conditioned results must remain bitwise identical.
            assert r[f'{m}_target_qp_ev']==float(old_rows[sid][f'{m}_target_qp_ev'])
            assert r[f'{m}_frequency_conditioned_qp_ev']==float(old_rows[sid][f'{m}_frequency_conditioned_qp_ev'])
            changes.append({'structure_id':sid,'metric':m,'old_fixed_error_ev':float(old_rows[sid][f'{m}_fixed_frequency_abs_error_ev']),
                            'new_fixed_error_ev':r[f'{m}_fixed_frequency_abs_error_ev'],
                            'difference_ev':r[f'{m}_fixed_frequency_abs_error_ev']-float(old_rows[sid][f'{m}_fixed_frequency_abs_error_ev'])})
    summary={'structures':original.SIDS,'means_ev':means,'frequency_conditioned_smaller_error_count':wins,
             'target_continuation_vs_native_mae_ev':old_summary['target_continuation_vs_native_mae_ev'],
             'parameters':old_summary['parameters'],'fixed_frequency_recomputed_structures':original.SIDS,
             'fixed_frequency_archived_error_structures':[],
             'provenance_note':'All 15 fixed-frequency errors are calculated from original prediction matrices under the same continuation protocol as Target and frequency-conditioned predictions; no archived errors are used.',
             'max_fit_kkt':max(d['fit_diagnostics']['solver_kkt_residual'] for d in details),'all_qp_converged':True,
             'previous_mixed_means_ev':old_summary['means_ev'],'projection_checks':projections,
             'reused_identical_fit_count':70,'new_fixed_fit_count':20,
             'maximum_independently_verified_kkt':max(d['fit_diagnostics']['independently_verified_kkt'] for d in details),
             'historical_original10_protocol_checks':historical_checks}
    for name,values in [('metrics.csv',rows),('change_from_mixed.csv',changes)]:
        with (OUT/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    for name,obj in [('summary.json',summary),('qp_and_fit_details.json',details)]:
        (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
    source_paths=[SOURCE,FIXED/'manifest.json']+list(FIXED.glob('*.npy'))+list(FIXED.glob('*.npz'))
    (OUT/'input_sources.json').write_text(json.dumps([{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in source_paths],indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    tree=ast.parse(core.SOURCE.read_text(encoding='utf-8-sig'))
    method=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    start=next(i for i,n in enumerate(method.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='plt.rcParams.update')
    end=next(i for i in range(start,len(method.body)) if isinstance(method.body[i],ast.Expr) and isinstance(method.body[i].value,ast.Call) and ast.unparse(method.body[i].value.func)=='plt.close')
    namespace=dict(plt=plt,np=np,metrics=METRICS,methods=methods,rows=rows,means=means,
                   colors={'frequency_conditioned':'#f58518','fixed_frequency':'#4c78a8'},
                   method_labels={'frequency_conditioned':'Frequency-conditioned','fixed_frequency':'Fixed-frequency'},
                   OUTPUT_STEM=OUT/'figure6_causal_frontier_errors')
    exec(compile(ast.fix_missing_locations(ast.Module(body=method.body[start:end+1],type_ignores=[])),str(core.SOURCE),'exec'),namespace)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    main()
