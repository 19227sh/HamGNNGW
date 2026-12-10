"""Compare pole spacings and a grid-normalized smoothing control near the rightmost peak."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
import generate_fig03_preview as f
from interior_continuation import solve_interior

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'right_peak_diagnosis'


def job(args):
    label,state,delta,alpha,omega,sigma,energy,mu,h,vxc,exx,folder=args
    path=Path(folder)/f'{label}_state_{state:03d}.npz'
    if path.exists():
        data=np.load(path)
        return label,state,data['spectrum'].copy(),json.loads(str(data['diagnostic_json']))
    poles=np.linspace(-500,800,int(round(1300/delta))+1)
    with threadpool_limits(limits=1):
        residues,diag=solve_interior(omega,sigma,delta,alpha,poles)
        real_sigma=np.empty(len(energy),dtype=complex)
        for lo in range(0,len(energy),256):
            hi=min(lo+256,len(energy))
            real_sigma[lo:hi]=1/(energy[lo:hi,None]+0.5j-poles[None,:])@residues
        inverse=mu+energy/f.HA2EV+vxc+0.2j/f.HA2EV-real_sigma/f.HA2EV-h-exx
        spectrum=-np.imag(1/inverse)/(np.pi*f.HA2EV)
    np.savez_compressed(path,spectrum=spectrum,residues=residues,sigma_real_eV=real_sigma,diagnostic_json=json.dumps(diag))
    return label,state,spectrum,diag


def peak_metrics(curves,energy):
    peaks={}
    for label,curve in curves.items():
        i=int(np.argmax(curve))
        peaks[label]={'peak_position_eV':float(energy[i]),'peak_height_eV_inverse':float(curve[i])}
    peaks['absolute_peak_position_difference_eV']=abs(peaks['target']['peak_position_eV']-peaks['prediction']['peak_position_eV'])
    peaks['relative_peak_height_difference']=abs(peaks['target']['peak_height_eV_inverse']-peaks['prediction']['peak_height_eV_inverse'])/peaks['target']['peak_height_eV_inverse']
    peaks['curve_relative_l2']=float(np.linalg.norm(curves['target']-curves['prediction'])/np.linalg.norm(curves['target']))
    return peaks


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    source=np.load(f.SOURCE_PATH)
    full=np.load(f.OUTPUT_STEM.with_suffix('.npz'))
    full_energy=full['energy_ev']
    window=(full_energy>=21)&(full_energy<=28)
    energy=full_energy[window]
    indices=f.select_frequency_indices(len(source['omega_imag_ha']),32)
    mu=float(source['chemical_potential_ha'])
    keep,_=f.state_mask(source['h_ks_ha'],mu)
    omega=source['omega_imag_ha'][indices]*f.HA2EV
    report={'window_eV':[21,28],'frequency_count':len(indices),'unchanged_support_eV':[-500,800],'results':{},'state_decomposition':{}}
    spectra={'energy_ev':energy}
    current_meta=json.loads(f.OUTPUT_STEM.with_suffix('.json').read_text(encoding='utf-8'))
    current_states={}
    # Read the complete current-grid state cache using exactly the generator key.
    for label,key in [('target','sigma_target_ks_ha'),('prediction','sigma_prediction_ks_ha')]:
        sigma=source[key][indices]
        poles=full['poles_ev']
        digest=hashlib.sha256()
        for value in (omega,sigma,source['h_ks_ha'],source['vxc_ks_ha'],source['exx_ks_ha'],full_energy,keep,poles,np.array([0.1,1e-4,mu])):
            digest.update(np.ascontiguousarray(value).tobytes())
        folder=ROOT/'results'/'state_cache_interior'/digest.hexdigest()[:20]
        current_states[label]={}
        for state in np.flatnonzero(keep):
            data=np.load(folder/f'state_{state:03d}.npz')
            current_states[label][int(state)]=data['spectrum'][window]
    curves={label:full[label][window] for label in ('target','prediction')}
    report['results']['d0p1_alpha1e-4']=peak_metrics(curves,energy)
    for label in curves:
        spectra[f'd0p1_alpha1e-4_{label}']=curves[label]
    report['state_decomposition']['d0p1_alpha1e-4']={}
    for label in current_states:
        peak_index=int(np.argmax(curves[label]))
        ranking=sorted([(state,float(curve[peak_index])) for state,curve in current_states[label].items()],key=lambda item:item[1],reverse=True)
        report['state_decomposition']['d0p1_alpha1e-4'][label]=[{'state_one_based':state+1,'contribution_at_total_peak':value,'fraction':value/curves[label][peak_index]} for state,value in ranking[:3]]
    for delta,alpha,name in [(1.0,1e-4,'d1_alpha1e-4'),(0.1,10.0,'d0p1_alpha10')]:
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        jobs=[]
        for label,key in [('target','sigma_target_ks_ha'),('prediction','sigma_prediction_ks_ha')]:
            for state in np.flatnonzero(keep):
                jobs.append((label,int(state),delta,alpha,omega,source[key][indices,state,state]*f.HA2EV,energy,mu,source['h_ks_ha'][state,state],source['vxc_ks_ha'][state,state],source['exx_ks_ha'][state,state],str(folder)))
        states={'target':{},'prediction':{}}
        diagnostics={'target':{},'prediction':{}}
        with ProcessPoolExecutor(max_workers=8) as pool:
            for future in as_completed([pool.submit(job,args) for args in jobs]):
                label,state,curve,diag=future.result()
                states[label][state]=curve
                diagnostics[label][state]=diag
        curves={label:np.sum([states[label][state] for state in sorted(states[label])],axis=0) for label in states}
        report['results'][name]=peak_metrics(curves,energy)
        report['results'][name]['diagnostics']={label:{str(state+1):diag for state,diag in diagnostics[label].items()} for label in diagnostics}
        report['state_decomposition'][name]={}
        for label in curves:
            spectra[f'{name}_{label}']=curves[label]
            pi=int(np.argmax(curves[label]))
            ranking=sorted([(state,float(curve[pi])) for state,curve in states[label].items()],key=lambda item:item[1],reverse=True)
            report['state_decomposition'][name][label]=[{'state_one_based':state+1,'contribution_at_total_peak':value,'fraction':value/curves[label][pi]} for state,value in ranking[:3]]
        print(name,{k:v for k,v in report['results'][name].items() if k!='diagnostics'},flush=True)
    report['d0p1_original_alpha_diagnostics']=current_meta['causal_nnls_diagnostics']
    report['normalization_control']='For smooth pole density rho, residues R_j~h*rho(E_j), so sum (D2 R_j)^2 ~ h^5 integral |rho_second_derivative|^2 dE. h=0.1 requires alpha=10 to preserve the continuum weight of h=1, alpha=1e-4. This is a grid-scaling diagnostic, not a selection of optimal alpha.'
    (OUT/'right_peak_diagnosis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'right_peak_curves.npz',**spectra)
    print('right peak diagnosis saved',flush=True)
