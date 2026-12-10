from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2] / 'fig03_h2o_spectra'
data=root/'data'
raw=np.load(data/'mono_structure0_ks.npz')
out={k:raw[k] for k in raw.files}
out['source_note']=np.array('Exported on Oriental from the full version_1 mono inference: structure 0 target/prediction complex self-energy reconstructed and rotated to the KS basis.')
out['broadening_eV']=np.array(0.1)
np.savez(data/'h2o_fig3_source_data.npz',**out)
print(data/'h2o_fig3_source_data.npz', {k:out[k].shape for k in out})
