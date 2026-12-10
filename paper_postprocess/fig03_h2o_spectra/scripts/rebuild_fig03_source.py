from __future__ import annotations
import json
import numpy as np
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
FIG=HERE.parent
DATA=FIG/"data"
HA2EV=27.21138602
NAO_MAX=14
N_FREQ=32
ROOT=Path(__file__).resolve().parents[2]
HELPER=ROOT/"fig05_h2o_mix_structure04"/"scripts"/"vendor"
sys.path.insert(0,str(HELPER))
from rebuild_same_source_ac import graph_sort_key, load_reference_matrices, restore_matrix_from_blocks
from utilsaims import read_self_energy_binary

def main():
    graph_path=Path(__file__).resolve().parents[2] / 'fig03_h2o_spectra/data/mono_graph_data.npz'
    if not graph_path.exists():
        graph_path=Path(__file__).resolve().parents[2] / 'fig03_h2o_spectra/data/mono_graph_data.npz'
    graphs=np.load(graph_path,allow_pickle=True)["graph"].item()
    keys=sorted([k for k in graphs if int(k)==0],key=int)
    if len(keys)!=N_FREQ: raise ValueError(f"structure0 frequency count={len(keys)}")
    rt=np.load(DATA/"target_real.npy"); rp=np.load(DATA/"prediction_real.npy")
    it=np.load(DATA/"target_imag.npy"); ip=np.load(DATA/"prediction_imag.npy")
    allkeys=sorted(graphs,key=int); key_index={k:i for i,k in enumerate(allkeys)}
    rows=len(graphs[keys[0]].z)+np.asarray(graphs[keys[0]].edge_index).shape[1]
    source=DATA / "h2o_fig3_source_data.npz"
    ref=np.load(source)
    # Select rows belonging to structure 0 and restore predicted/target self-energy matrices.
    tgt=[]; pred=[]
    for key in keys:
        ix=key_index[key]; lo=ix*rows; hi=lo+rows; graph=graphs[key]
        tgt.append(restore_matrix_from_blocks(graph,rt[lo:hi]+1j*it[lo:hi],HELPER,NAO_MAX))
        pred.append(restore_matrix_from_blocks(graph,rp[lo:hi]+1j*ip[lo:hi],HELPER,NAO_MAX))
    lb,ub,mu,eig,_overlap,h,exx,vxc=load_reference_matrices(HELPER,0,0)
    rotate=lambda mats: np.asarray([eig.conj().T@m@eig for m in mats])[:,lb:ub,lb:ub]
    source_out={k:ref[k] for k in ref.files if k not in ("sigma_target_ks_ha","sigma_prediction_ks_ha","source_note")}
    source_out["sigma_target_ks_ha"]=rotate(tgt)
    source_out["sigma_prediction_ks_ha"]=rotate(pred)
    source_out["source_note"]=np.array("Latest Oriental full-data version_1 mono inference; structure 0 reconstructed from graph block outputs and rotated to KS basis.")
    # use the H2O structure-0 reference matrices from archived figure 3, which has matching 24-state basis.
    source_out["h_ks_ha"]=ref["h_ks_ha"]; source_out["vxc_ks_ha"]=ref["vxc_ks_ha"]; source_out["exx_ks_ha"]=ref["exx_ks_ha"]; source_out["chemical_potential_ha"]=ref["chemical_potential_ha"]
    np.savez(DATA/"h2o_fig3_source_data.npz",**source_out)
    print("wrote",DATA/"h2o_fig3_source_data.npz",source_out["sigma_prediction_ks_ha"].shape)
if __name__=="__main__": main()
