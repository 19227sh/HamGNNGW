"""Verify the requested grid, fits, spectra and unchanged article file."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
STEM=ROOT/'results'/'fig03_h2o_d0p1eV_poles_m500_p800_preview'

if __name__ == '__main__':
    report=json.loads(STEM.with_suffix('.json').read_text(encoding='utf-8'))
    params=json.loads((ROOT/'reproduction_parameters.json').read_text(encoding='utf-8'))
    data=np.load(STEM.with_suffix('.npz'))
    poles=data['poles_ev']
    assert len(poles)==13001 and poles[0]==-500 and poles[-1]==800
    assert np.allclose(np.diff(poles),0.1,atol=1e-12,rtol=0)
    method=report['analytic_continuation']
    assert method['support_eV']==[-500.0,800.0]
    assert method['pole_step_eV']==0.1 and method['smoothness_alpha']==1e-4
    assert method['real_weight']==1.0 and method['imaginary_weight']==0.5
    assert method['self_energy_broadening_gamma_eV']==0.5
    assert method['green_function_broadening_eta_eV']==0.2
    assert report['retained_state_count']==11 and report['frequency_count']==32
    assert report['xlim_eV']==[-40.0,35.0] and report['energy_step_eV']==0.01
    diagnostics=sum(report['causal_nnls_diagnostics'].values(),[])
    assert len(diagnostics)==22
    max_kkt=max(d['solver_kkt_residual'] for d in diagnostics)
    assert max_kkt<1e-7
    states=list((ROOT/'results'/'state_cache_interior').glob('*/state_*.npz'))
    assert len(states)==22
    minimum_residue=np.inf
    for path in states:
        with np.load(path) as state:
            assert len(state['residues'])==13001
            assert np.all(np.isfinite(state['residues'])) and np.min(state['residues'])>=0
            assert np.all(np.isfinite(state['spectrum'])) and np.min(state['spectrum'])>=0
            minimum_residue=min(minimum_residue,float(np.min(state['residues'])))
    curve_checks={}
    for label in ('target','prediction'):
        spectrum=data[label]
        assert np.all(np.isfinite(spectrum)) and spectrum.min()>=0
        curve_checks[label]={'minimum':float(spectrum.min()),'maximum':float(spectrum.max())}
    original=Path(params['original_article_pdf'])
    actual_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    assert actual_hash==params['original_article_pdf_sha256']
    result={'passed':True,'poles':len(poles),'pole_step_eV':0.1,'pole_range_eV':[float(poles[0]),float(poles[-1])],
            'fit_count':len(diagnostics),'maximum_kkt_residual':max_kkt,
            'all_residues_finite_and_nonnegative':True,'minimum_residue':minimum_residue,
            'spectra':curve_checks,'article_pdf_unchanged':True,'article_pdf_sha256':actual_hash}
    (ROOT/'results'/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
