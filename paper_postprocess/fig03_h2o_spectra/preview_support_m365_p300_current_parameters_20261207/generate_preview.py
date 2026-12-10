from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os,sys,json,time,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/'preview_deltaE0p1_poles_m500_p800'
sys.path.insert(0,str(ORIGINAL))
import generate_fig03_preview as f
from interior_continuation import solve_interior
OUT=ROOT/'results'
POLES=np.linspace(-365.0,300.0,6651)
DELTA=0.1
ALPHA=10.0

def state_job(args):
    label,state,omega,sigma,energy,mu,h,vxc,exx=args
    target=OUT/'state_cache'/f'{label}_state_{state:03d}.npz'
    if target.exists():
        with np.load(target) as z: return label,state,z['spectrum'].copy(),json.loads(str(z['diagnostic_json']))
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        residues,diag=solve_interior(omega,sigma,DELTA,ALPHA,POLES)
        sigma_real=np.empty(len(energy),dtype=complex)
        for lo in range(0,len(energy),128):
            hi=min(lo+128,len(energy))
            sigma_real[lo:hi]=(1/(energy[lo:hi,None]+0.5j-POLES[None,:]))@residues
        inverse=mu+energy/f.HA2EV+vxc+0.2j/f.HA2EV-sigma_real/f.HA2EV-h-exx
        spectrum=-np.imag(1/inverse)/(np.pi*f.HA2EV)
    assert np.all(np.isfinite(spectrum)) and spectrum.min()>=0
    diag={**diag,'elapsed_seconds':time.perf_counter()-start,'label':label,'state_zero_based':state}
    np.savez_compressed(target,spectrum=spectrum,residues=residues,poles_ev=POLES,diagnostic_json=json.dumps(diag))
    return label,state,spectrum,diag

def main():
    (OUT/'state_cache').mkdir(parents=True,exist_ok=True)
    source=np.load(f.SOURCE_PATH)
    baseline=np.load(ORIGINAL/'right_peak_diagnosis/alpha10_full_comparison.npz')
    energy=baseline['energy_ev'].copy()
    indices=f.select_frequency_indices(len(source['omega_imag_ha']),32)
    mu=float(source['chemical_potential_ha'])
    keep,_=f.state_mask(source['h_ks_ha'],mu)
    states=np.flatnonzero(keep)
    assert len(states)==11
    omega=source['omega_imag_ha'][indices]*f.HA2EV
    jobs=[]
    for label,key in [('target','sigma_target_ks_ha'),('prediction','sigma_prediction_ks_ha')]:
        for state in states:
            jobs.append((label,int(state),omega,source[key][indices,state,state]*f.HA2EV,energy,mu,source['h_ks_ha'][state,state],source['vxc_ks_ha'][state,state],source['exx_ks_ha'][state,state]))
    values={};diagnostics=[]
    print(f'Figure 3: {len(jobs)} states, {len(POLES)} poles, unscaled penalty coefficient {ALPHA}',flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(state_job,args) for args in jobs]
        for future in as_completed(futures):
            label,state,curve,diag=future.result()
            values[label,state]=curve;diagnostics.append(diag)
            print(f'Figure 3 {len(values)}/{len(jobs)} {label} state {state+1}, KKT={diag["solver_kkt_residual"]:.2g}, {diag["elapsed_seconds"]:.1f}s',flush=True)
    curves={label:np.sum([values[label,int(state)] for state in states],axis=0) for label in ['target','prediction']}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18,'axes.labelsize':22,'legend.fontsize':16,'axes.linewidth':1.5,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8,6),dpi=220)
    ax.plot(energy,curves['target'],color=f.TARGET_COLOR,alpha=f.TARGET_ALPHA,lw=3.5,label='Target')
    ax.plot(energy,curves['prediction'],color=f.PREDICTION_COLOR,lw=2,label='Prediction')
    visible=(energy>=-40)&(energy<=35)
    ax.set(xlim=(-40,35),ylim=(0,1.1*max(curves[s][visible].max() for s in curves)),xlabel=r'$\omega-\mu$ (eV)',ylabel=r'$A(\omega-\mu)$ (eV$^{-1}$)')
    ax.set_xticks([-40,-20,0,20]);ax.legend(loc='upper left',frameon=True,handlelength=2.3);fig.tight_layout(pad=.8)
    stem=OUT/'fig03_support_m365_p300_current_parameters'
    fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=220);plt.close(fig)
    np.savez_compressed(stem.with_suffix('.npz'),energy_ev=energy,poles_ev=POLES,target=curves['target'],prediction=curves['prediction'],old_target=baseline['d0p1_alpha10_target'],old_prediction=baseline['d0p1_alpha10_prediction'])
    report={'changed_parameter':{'pole_support_eV':{'old':[-500,800],'new':[-365,300]},'pole_count':{'old':13001,'new':6651}},'unchanged_parameters':{'delta_E_eV':DELTA,'unscaled_second_difference_penalty_coefficient':ALPHA,'gamma_eV':0.5,'eta_eV':0.2,'real_weight':1.0,'imaginary_weight':0.5,'frequency_count':32,'state_indices_zero_based':states.tolist(),'display_xlim_eV':[-40,35],'evaluation_energy_grid_identical_to_current_figure':True},'source_path':str(f.SOURCE_PATH),'source_sha256':hashlib.sha256(Path(f.SOURCE_PATH).read_bytes()).hexdigest(),'original_renderer':str(ORIGINAL/'compare_alpha10_full.py'),'diagnostics':diagnostics,'maximum_kkt_residual':max(d['solver_kkt_residual'] for d in diagnostics),'outputs':{ext:str(stem.with_suffix('.'+ext)) for ext in ['png','pdf','npz']}}
    stem.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('FIGURE 3 COMPLETE '+str(stem.with_suffix('.png')),flush=True)

if __name__=='__main__':main()
