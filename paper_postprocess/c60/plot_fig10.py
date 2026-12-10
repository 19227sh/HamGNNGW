"""Replot the saved C60 structure-091 curve; no continuation refit."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
z=np.genfromtxt(root/'plot_tables/structure091_spectra_absolute_minus30_50.csv',delimiter=',',names=True)
mu=json.loads((root/'metadata.json').read_text())['chemical_potential_eV']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18,'axes.labelsize':22,'legend.fontsize':16,'axes.linewidth':1.5,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8,6),dpi=220)
e=z['absolute_energy_eV']-mu
ax.plot(e,z['target'],color='#4f8fbd',alpha=.82,lw=3.5,label='Target')
ax.plot(e,z['prediction'],color='#ff7f0e',lw=2,label='Prediction')
ax.set(xlim=(-30-mu,50-mu),ylim=(0,1.1*max(z['target'].max(),z['prediction'].max())),xlabel=r'$\omega-\mu$ (eV)',ylabel=r'$A(\omega-\mu)$ (eV$^{-1}$)')
ax.set_xticks([-20,0,20,40]);ax.legend(loc='upper left',frameon=True,handlelength=2.3)
fig.tight_layout(pad=.8)
out=root/'results';out.mkdir(exist_ok=True)
for ext in ('png','pdf'):fig.savefig(out/f'fig10_c60_spectra.{ext}',dpi=220)
plt.close(fig)
print(out)
