"""Analyze how the GW Target itself changes across alpha=10,100,1000.

All comparisons retain the same support, spacing, data and broadenings.
Peak positions are sampled on the existing 0.01-eV evaluation grid.
Integrals refer only to the displayed finite energy interval.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
FIGROOT = ROOT.parent
DATA = ROOT / 'results'
OUT = DATA / 'target_stability'
ALPHAS = (10, 100, 1000)
WINDOWS = {'full': (-35,35), 'negative': (-35,0), 'positive_main': (0,15),
           'high_energy': (15,35), 'far_high_energy': (20,35)}


def shape_metrics(x, reference, trial, lo, hi):
    mask = (x >= lo) & (x <= hi)
    a, b, e = reference[mask], trial[mask], x[mask]
    return {'relative_l2': float(np.linalg.norm(b-a)/np.linalg.norm(a)),
            'mae_eV_inverse': float(np.mean(np.abs(b-a))),
            'reference_integral': float(np.trapezoid(a,e)),
            'trial_integral': float(np.trapezoid(b,e)),
            'integral_relative_change': float(np.trapezoid(b,e)/np.trapezoid(a,e)-1)}


def match_peaks(x, reference, trial):
    pa, _ = find_peaks(reference, height=.25*reference.max(), prominence=.05*reference.max(), distance=20)
    pb, _ = find_peaks(trial, prominence=.001*trial.max(), distance=10)
    distance = np.abs(x[pa,None] - x[pb][None,:])
    allowed = distance <= .25
    # Dummy columns permit unmatched peaks rather than forcing a distant match.
    cost = np.hstack([np.where(allowed,distance,100.), np.full((len(pa),len(pa)),.251)])
    rows, cols = linear_sum_assignment(cost)
    matched, unmatched = [], []
    for i,j in zip(rows,cols):
        if j >= len(pb) or not allowed[i,j]:
            unmatched.append(float(x[pa[i]]))
            continue
        p,q = pa[i],pb[j]
        matched.append({'reference_peak_eV': float(x[p]), 'trial_peak_eV': float(x[q]),
                        'peak_shift_eV': float(x[q]-x[p]),
                        'reference_height_eV_inverse': float(reference[p]),
                        'trial_height_eV_inverse': float(trial[q]),
                        'height_relative_change': float(trial[q]/reference[p]-1)})
    return {'reference_major_peak_count':len(pa), 'matched':matched, 'unmatched_reference_peaks_eV':unmatched}


def main():
    OUT.mkdir(exist_ok=True)
    baseline = FIGROOT/'preview_deltaE0p1_alpha10_poles_m365_p300'/'results'/'figure7_spectra.npz'
    arrays = {10:np.load(baseline), 100:np.load(DATA/'alpha100_spectra.npz'), 1000:np.load(DATA/'alpha1000_spectra.npz')}
    energy = arrays[10]['energy_ev']
    for alpha in ALPHAS:
        np.testing.assert_array_equal(arrays[alpha]['energy_ev'],energy)
    curves = {a:{sid:arrays[a][f'structure_{sid}_target'] for sid in range(1,5)} for a in ALPHAS}
    report = {'reference_alpha':10, 'alphas':list(ALPHAS),
              'parameters':{'pole_spacing_eV':.1,'pole_support_eV':[-365,300],'gamma_eV':.5,'eta_eV':.2},
              'energy_grid_resolution_eV':.01,'windows_eV':WINDOWS,
              'peak_matching_method':{'reference_peak_height_fraction_of_global_max':.25,
                                      'reference_peak_prominence_fraction_of_global_max':.05,
                                      'reference_minimum_peak_separation_eV':.2,
                                      'trial_peak_prominence_fraction_of_global_max':.001,
                                      'maximum_allowed_position_match_eV':.25,
                                      'assignment':'one-to-one minimum-distance assignment with explicit unmatched peaks'},
              'limitations':['Integrals are finite-window spectral weight, not the all-energy sum rule.',
                             'alpha=10 is a comparison reference, not independent exact real-axis ground truth.'],
              'structures':{},'fixed_target10_prediction_agreement':{},'pooled_target_drift':{}}
    peak_rows=[]
    for sid in range(1,5):
        ref = curves[10][sid]
        report['structures'][str(sid)]={}
        for alpha in ALPHAS:
            trial=curves[alpha][sid]
            p,q=int(ref.argmax()),int(trial.argmax())
            metrics={'global_peak_reference_eV':float(energy[p]),'global_peak_trial_eV':float(energy[q]),
                     'global_peak_shift_eV':float(energy[q]-energy[p]),
                     'global_peak_reference_height_eV_inverse':float(ref[p]),
                     'global_peak_trial_height_eV_inverse':float(trial[q]),
                     'global_peak_height_relative_change':float(trial[q]/ref[p]-1),
                     'windows':{name:shape_metrics(energy,ref,trial,*window) for name,window in WINDOWS.items()},
                     'major_peaks':match_peaks(energy,ref,trial)}
            report['structures'][str(sid)][str(alpha)]=metrics
            peak_rows.extend({'structure':sid,'alpha':alpha,**row} for row in metrics['major_peaks']['matched'])
    for alpha in ALPHAS:
        report['fixed_target10_prediction_agreement'][str(alpha)]={}
        report['pooled_target_drift'][str(alpha)]={}
        for name,(lo,hi) in WINDOWS.items():
            mask=(energy>=lo)&(energy<=hi)
            reference=np.concatenate([curves[10][sid][mask] for sid in range(1,5)])
            trial=np.concatenate([curves[alpha][sid][mask] for sid in range(1,5)])
            report['pooled_target_drift'][str(alpha)][name]=float(np.linalg.norm(trial-reference)/np.linalg.norm(reference))
            report['fixed_target10_prediction_agreement'][str(alpha)][name]={}
            for label in ('frequency_conditioned','fixed_frequency'):
                prediction=np.concatenate([arrays[alpha][f'structure_{sid}_{label}'][mask] for sid in range(1,5)])
                report['fixed_target10_prediction_agreement'][str(alpha)][name][label]=float(np.linalg.norm(prediction-reference)/np.linalg.norm(reference))
    (OUT/'target_stability_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (OUT/'matched_major_target_peaks.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(peak_rows[0]))
        writer.writeheader();writer.writerows(peak_rows)
    colors={10:'#343a40',100:'#2878b5',1000:'#d34a24'}
    styles={10:'-',100:'--',1000:'-.'}
    titles={1:r'(a) $(\mathrm{CH_3})_2\mathrm{CHOH}$',2:r'(b) $\mathrm{CH_3CH_2CHO}$',
            3:r'(c) $\mathrm{CH_3CH_2CH_2OH}$',4:r'(d) $\mathrm{CH_3CH_2OCH_3}$'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':12,
                         'legend.fontsize':11,'pdf.fonttype':42})
    def plot(ax,sid):
        for alpha in ALPHAS:
            ax.plot(energy,curves[alpha][sid],color=colors[alpha],ls=styles[alpha],lw=1.6,
                    label=rf'$\alpha={alpha}$')
    with PdfPages(OUT/'target_alpha10_100_1000_stability.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(11,7),dpi=200,sharex=True,sharey=True)
        for ax,sid in zip(axes.flat,range(1,5)):
            plot(ax,sid)
            ax.set_xlim(-35,35);ax.set_ylim(bottom=0)
            ax.set_title(titles[sid],loc='left',pad=8)
        for ax in axes[:,0]:ax.set_ylabel(r'$A_{\mathrm{Target}}$ (eV$^{-1}$)')
        for ax in axes[1]:ax.set_xlabel(r'$\omega-\mu$ (eV)')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
        fig.tight_layout(rect=(0,0,1,.95),pad=1.2)
        fig.savefig(OUT/'target_full_spectrum_overlay.png',dpi=200)
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(4,2,figsize=(11,11),dpi=180,sharex='col')
        for i,sid in enumerate(range(1,5)):
            for j,(lo,hi) in enumerate([(-25,-16),(15,25)]):
                ax=axes[i,j];plot(ax,sid)
                mask=(energy>=lo)&(energy<=hi)
                ymax=max(curves[a][sid][mask].max() for a in ALPHAS)
                ax.set(xlim=(lo,hi),ylim=(0,1.08*ymax))
                ax.set_title(titles[sid],loc='left',fontsize=10,pad=7)
                if j==0:ax.set_ylabel(r'$A_{\mathrm{Target}}$ (eV$^{-1}$)')
                if i==3:ax.set_xlabel(r'$\omega-\mu$ (eV)')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
        fig.tight_layout(rect=(0,0,1,.96),pad=1.2,h_pad=1.0)
        fig.savefig(OUT/'target_sensitive_regions_overlay.png',dpi=180)
        pdf.savefig(fig);plt.close(fig)
    print('alpha=10 -> 1000 Target stability:',flush=True)
    for sid in range(1,5):
        m=report['structures'][str(sid)]['1000']
        matches=m['major_peaks']['matched']
        print(json.dumps({'structure':sid,'main_peak_eV':[m['global_peak_reference_eV'],m['global_peak_trial_eV']],
                          'main_peak_height_change_percent':100*m['global_peak_height_relative_change'],
                          'full_spectrum_relative_l2_percent':100*m['windows']['full']['relative_l2'],
                          'high_energy_relative_l2_percent':100*m['windows']['high_energy']['relative_l2'],
                          'displayed_integral_change_percent':100*m['windows']['full']['integral_relative_change'],
                          'matched_major_peak_count':len(matches),
                          'max_major_peak_position_change_eV':max(abs(p['peak_shift_eV']) for p in matches),
                          'major_peak_height_change_percent_range':[100*min(p['height_relative_change'] for p in matches),100*max(p['height_relative_change'] for p in matches)],
                          'unmatched_peaks':m['major_peaks']['unmatched_reference_peaks_eV']}),flush=True)
    print('Fixed Target10 prediction agreement:',json.dumps(report['fixed_target10_prediction_agreement']),flush=True)
    print(OUT/'target_alpha10_100_1000_stability.pdf',flush=True)


if __name__=='__main__':
    main()
