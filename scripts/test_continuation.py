"""Small independent SciPy-vs-QP objective and causality checks; no paper data."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from paper_postprocess.continuation import fit_residues,sigma_retarded,diagonal_spectrum

def main():
    poles=np.linspace(-6,6,41);omega=np.geomspace(0.08,30,24)
    true=np.zeros(41);true[9]=1.4;true[29]=0.7
    sigma=(1/(1j*omega[:,None]-poles))@true
    reports=[]
    for normalized in (False,True):
        a,da=fit_residues(omega,sigma,poles,0.002,grid_normalized=normalized,solver='scipy')
        b,db=fit_residues(omega,sigma,poles,0.002,grid_normalized=normalized,solver='clarabel')
        np.testing.assert_allclose(db['objective'],da['objective'],rtol=2e-5,atol=1e-9)
        np.testing.assert_allclose(a,b,rtol=0,atol=3e-5)
        energy=np.linspace(-10,10,1001)
        ret=sigma_retarded(energy,poles,b)
        spectrum=diagonal_spectrum(energy,-1.0,-2.0,poles,b)
        assert np.isfinite(spectrum).all() and spectrum.min()>=0 and ret.imag.max()<=0
        reports.append({'normalized':normalized,'max_coefficient_delta':float(abs(a-b).max()),**db})
    target=Path(__file__).resolve().parents[1]/'validation/continuation_report.json'
    target.write_text(json.dumps({'status':'PASS','cases':reports},indent=2)+'\n')
    print('CONTINUATION_PASS',target)

if __name__=='__main__':main()
