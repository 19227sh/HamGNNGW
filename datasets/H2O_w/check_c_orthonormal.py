import numpy as np
import torch
import math
from torch_geometric.loader import DataLoader

p = "/data/home/df_iopcas_shenwd/HamGNN/test_H2O_w/gen_data/graph_data_se_w_imag.npz"
data = np.load(p, allow_pickle=True)["graph"].item()
g = next(iter(data.values()))
# Reconstruct full overlap for this H2O graph with the same block order.
basis_def = {
    1: torch.tensor([0, 1, 3, 4, 5], dtype=torch.long),
    8: torch.tensor(list(range(14)), dtype=torch.long),
}
nao = 14
z = g.z.long()
edge_index = g.edge_index.long()
node_count = int(z.numel())
edge_count = int(edge_index.shape[1])
blocks = g.overlap
orbital_indices = [basis_def[int(zz.item())] for zz in z]
orbital_counts = [len(idx) for idx in orbital_indices]
offsets = [0]
for n in orbital_counts[:-1]:
    offsets.append(offsets[-1] + n)
total_orb = sum(orbital_counts)
S = blocks.new_zeros((total_orb, total_orb))
for atom_i, idx in enumerate(orbital_indices):
    block = blocks[atom_i].reshape(nao, nao)
    oi = offsets[atom_i]
    ni = len(idx)
    S[oi:oi+ni, oi:oi+ni] = block[idx[:, None], idx[None, :]]
for edge_i in range(edge_count):
    src = int(edge_index[0, edge_i].item())
    dst = int(edge_index[1, edge_i].item())
    row_idx = orbital_indices[src]
    col_idx = orbital_indices[dst]
    block = blocks[node_count + edge_i].reshape(nao, nao)
    os = offsets[src]
    od = offsets[dst]
    S[os:os+len(row_idx), od:od+len(col_idx)] = block[row_idx[:, None], col_idx[None, :]]
C = g.ks_eigenvectors
if C.ndim == 3 and C.shape[0] == 1:
    C = C[0]
S = S.to(dtype=C.dtype)
I = torch.eye(C.shape[0], dtype=C.dtype)
err_csc = torch.max(torch.abs(C.conj().T @ S @ C - I)).item()
err_cc = torch.max(torch.abs(C.conj().T @ C - I)).item()
print("ks_shape", tuple(C.shape))
print("S_shape", tuple(S.shape))
print("max_abs_Cdag_S_C_minus_I", err_csc)
print("max_abs_Cdag_C_minus_I", err_cc)
