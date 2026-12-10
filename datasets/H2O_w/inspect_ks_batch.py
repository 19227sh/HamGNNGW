import numpy as np
import torch
from torch_geometric.loader import DataLoader
p = "/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/gen_data/graph_data_se_w_imag.npz"
data = np.load(p, allow_pickle=True)["graph"].item()
items = [data[k] for k in list(data.keys())[:4]]
loader = DataLoader(items, batch_size=4, shuffle=False)
b = next(iter(loader))
print("num_graphs", b.num_graphs)
for name in ["z","batch","node_counts","edge_index","hamiltonian","Hon","Hoff","overlap","Son","Soff","ks_eigenvectors","w","freq_index","frequency_id","structure_id"]:
    if hasattr(b, name):
        v = getattr(b, name)
        if torch.is_tensor(v):
            print(name, tuple(v.shape), v.dtype, "device", v.device)
        else:
            print(name, type(v), v)
    else:
        print(name, "MISSING")
print("keys", list(b.keys()))
