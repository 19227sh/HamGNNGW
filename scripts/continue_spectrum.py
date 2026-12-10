"""Continue a numeric-only diagonal self-energy NPZ; all inputs use eV.

Required arrays: omega_imag_eV (nf,), sigma_iw_eV (nf,ns),
static_eV (ns,), mu_eV (scalar), energy_eV (ne,).
static = diag(H_KS+Sigma_x-v_xc), all in a common absolute energy zero.
"""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from paper_postprocess.continuation import fit_residues,diagonal_spectrum

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--support',nargs=2,type=float,default=[-365,300])
    p.add_argument('--step',type=float,default=0.1);p.add_argument('--alpha',type=float,required=True)
    p.add_argument('--grid-normalized',action='store_true')
    p.add_argument('--gamma',type=float,default=0.5);p.add_argument('--eta',type=float,default=0.2)
    a=p.parse_args()
    if a.output.suffix!='.npz':p.error('Output filename must end with .npz')
    if a.output.exists():p.error('Output already exists; choose a new filename')
    if a.step<=0 or a.support[1]<=a.support[0]:p.error('Need ordered support and positive step')
    count=(a.support[1]-a.support[0])/a.step
    if not np.isclose(count,round(count)):p.error('Support width must be divisible by step')
    poles=np.linspace(*a.support,round(count)+1)
    with np.load(a.input,allow_pickle=False) as z:
        omega=z['omega_imag_eV'];sigma=z['sigma_iw_eV'];static=z['static_eV'];mu=float(z['mu_eV']);energy=z['energy_eV']
    if sigma.shape!=(len(omega),len(static)):p.error('sigma must have shape (frequency,state)')
    total=np.zeros_like(energy,dtype=float);residues=[];reports=[]
    for i in range(len(static)):
        r,d=fit_residues(omega,sigma[:,i],poles,a.alpha,grid_normalized=a.grid_normalized)
        total+=diagonal_spectrum(energy,mu,static[i],poles,r,a.gamma,a.eta)
        residues.append(r);reports.append(d)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,energy_eV=energy,spectrum_eV_inverse=total,poles_eV=poles,residues=np.asarray(residues),
        mu_eV=mu,static_eV=static,parameters_json=json.dumps({'alpha':a.alpha,'grid_normalized':a.grid_normalized,'gamma':a.gamma,'eta':a.eta,'diagnostics':reports}))
    print(a.output)

if __name__=='__main__':main()
