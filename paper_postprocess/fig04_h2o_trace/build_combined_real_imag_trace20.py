from __future__ import annotations
import csv, sys
from collections import OrderedDict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

BASE = Path(__file__).parent
DATA = BASE
OUT = BASE
COLORS = OrderedDict([('H2O','#4c78a8'), ('(H2O)2','#009e73'), ('(H2O)3','#c44e52'), ('(H2O)4','#8063b8')])
XMIN, XMAX = 0.01528400253862803, 10000.0
FIGURE_DPI = 300
FIGSIZE = (3.35, 4.5)
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8

def read_avg(path):
    with path.open(newline='', encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    return {
        'omega': np.array([float(r['omega_ev']) for r in rows]),
        'target_re': np.array([float(r['target_mean_re_ev']) for r in rows]),
        'pred_re': np.array([float(r['prediction_mean_re_ev']) for r in rows]),
        'target_im': np.array([float(r['target_mean_im_ev']) for r in rows]),
        'pred_im': np.array([float(r['prediction_mean_im_ev']) for r in rows]),
    }

def read_n4():
    rows=[]
    with (DATA/'n4_average_trace.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    return {
      'omega':np.array([float(r['omega_ev']) for r in rows]),
      'target_re':np.array([float(r['target_re_ev']) for r in rows]),
      'pred_re':np.array([float(r['oriental_re_ev']) for r in rows]),
      'target_im':np.array([float(r['target_im_ev']) for r in rows]),
      'pred_im':np.array([float(r['oriental_im_ev']) for r in rows]),
    }

def panel(ax, data, component, ylabel, label_x):
    for system, d in data.items():
        m=(d['omega']>=XMIN)&(d['omega']<=XMAX)
        ax.plot(d['omega'][m], d[f'target_{component}'][m], color=COLORS[system], lw=1.35, marker='o', markersize=3.0)
        ax.plot(d['omega'][m], d[f'pred_{component}'][m], color=COLORS[system], lw=1.35, marker='s', markersize=2.8, markerfacecolor='white', markeredgewidth=.9, alpha=.94)
    ax.set_xscale('log'); ax.set_xlim(XMIN,XMAX); ax.set_ylabel(ylabel); ax.tick_params(direction='out')
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10)); ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10)); ax.xaxis.set_minor_locator(mticker.LogLocator(base=10,subs=np.arange(2,10)*.1))
    if label_x: ax.set_xlabel(r'$\omega$ (eV)')
    else: ax.tick_params(axis='x',labelbottom=False)

def main():
    plt.rcParams.update({
        'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': LEGEND_SIZE,
        'axes.linewidth': .8,
        'xtick.major.width': .7,
        'ytick.major.width': .7,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
    })
    data=OrderedDict([('H2O',read_avg(DATA/'n1_trace_average.csv')),('(H2O)2',read_avg(DATA/'n2_trace_average.csv')),('(H2O)3',read_avg(DATA/'n3_trace_average.csv')),('(H2O)4',read_n4())])
    # Keep the original article panel proportions and reserve margins for all labels.
    fig=plt.figure(figsize=FIGSIZE,dpi=FIGURE_DPI); gs=fig.add_gridspec(2,1,hspace=0); ar=fig.add_subplot(gs[0]); ai=fig.add_subplot(gs[1],sharex=ar)
    ar.patch.set_visible(False); ar.set_zorder(ai.get_zorder()+1)
    panel(ar,data,'re',r'$\mathrm{Tr}\,\mathrm{Re}\,\Sigma_c(i\omega)$ (eV)',False); panel(ai,data,'im',r'$\mathrm{Tr}\,\mathrm{Im}\,\Sigma_c(i\omega)$ (eV)',True); ai.spines['top'].set_visible(False)
    system_labels = {
        'H2O': r'$\mathrm{H_2O}$',
        '(H2O)2': r'$(\mathrm{H_2O})_2$',
        '(H2O)3': r'$(\mathrm{H_2O})_3$',
        '(H2O)4': r'$(\mathrm{H_2O})_4$',
    }
    fig.legend(handles=[Line2D([0],[0],color=c,lw=1.8,label=system_labels[s]) for s,c in COLORS.items()],loc='upper center',bbox_to_anchor=(.5,.985),ncol=2,frameon=False,fontsize=7.8,columnspacing=1,handlelength=2)
    ar.legend(handles=[Line2D([0],[0],color='black',lw=1.35,marker='o',markersize=3,label='Target'),Line2D([0],[0],color='black',lw=1.35,marker='s',markersize=2.8,markerfacecolor='white',label='Prediction')],loc='lower left',frameon=True,fontsize=7.8,handlelength=2,borderpad=.35,labelspacing=.25,handletextpad=.55)
    fig.subplots_adjust(left=.18,right=.97,bottom=.10,top=.88)
    png=OUT/'fig05_h2o_cluster_trace20_real_imag_combined.png'; pdf=OUT/'fig05_h2o_cluster_trace20_real_imag_combined.pdf'; fig.savefig(png,dpi=FIGURE_DPI); fig.savefig(pdf); plt.close(fig); print(png); print(pdf)
if __name__=='__main__': main()
