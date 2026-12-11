# FHI-aims interface and graph format

This guide describes the water converter actually shipped in
[`datasets/H2O_w/`](../datasets/H2O_w/), the current H/SE training schema, and
the connection to post-processing. The QM9/water production release retains
historical NPZ archives; C60 has its own per-structure array layout. See
[DATASETS.md](DATASETS.md) for those released files and their conversion limits.

## Exported calculation inputs

Run the electronic-structure calculation with a separately licensed FHI-aims
installation and the paper's calculation settings. The scripts here process
exported results; they do not supply a FHI-aims implementation or a calculation
submission driver. A standard text output alone is insufficient: the matrix
exports and frequency grid must also be present.

The water reader in `test_se_w.py` expects the following per-structure files.
Matrix naming templates are defined in `utilsaims.py:FN_FORMATS`.

| File / example filename | Content and role |
| --- | --- |
| `geometry.in`, `control.in`, `aims.out` | Geometry, calculation settings, state range and calculation metadata |
| `basis-indices.out` | Atomic-orbital ordering and block mapping |
| `self_energy_grid.dat` | Imaginary-frequency grid read by the binary-grid parser |
| `H_spin_01_kpt_000001.csc` | Static Hamiltonian in the NAO basis |
| `S_spin_01_kpt_000001.csc` | NAO overlap matrix |
| `C_spin_01_kpt_000001.csc` | KS eigenvector coefficients |
| `Sigmac_matr_spin_1_kpt_000001_freq_001.csc` | Correlation self-energy in the KS basis, one file for each frequency |

The water reader uses `read_elsi_to_csc_multiple_fn` with the `matrix_data`
archive prefix and expects `matrix_data.tar.gz`, with matrix members under
`matrix_data/`. Reading loose matrix files requires adapting that reader call.
The currently supplied water reader selects the first spin channel. Match the reader's naming and
state coverage when preparing new exports.

For continuation/spectral reconstruction, the helper also defines
`xc_matr_spin_1_kpt_000001.csc` and
`exact_x_matr_spin_1_kpt_000001.csc`. These provide the XC and exact-exchange
terms needed to assemble the static spectrum input. They are distinct from the
correlation self-energy labels read by the graph-generation path.

## Generate current-format water graphs

Edit `datasets/H2O_w/graph_data_gen_fhi_aims.yaml` for the local calculation
directories and a new output directory. Paths are resolved relative to the
working directory, not the YAML directory. For example, from the repository root:

```yaml
fhi_aims_out_path: /path/to/one-or-more-water-calculations/*
graph_data_save_path: /path/to/new-water-graphs
nao_max: 14
matrix_threshold: 1e-8
```

Some current reader filenames are fixed in `test_se_w.py`, including
`aims.out`, `basis-indices.out`, and `self_energy_grid.dat`; changing a YAML
filename alone does not rename all reader inputs. Use the filenames listed
above unless adapting the reader as well.

```bash
python datasets/H2O_w/generate_graph_data_parallel.py \
  --config datasets/H2O_w/graph_data_gen_fhi_aims.yaml \
  --workers 1 --split-workers 1
```

Start with one calculation directory when checking a new export. The generator
reads the KS-space correlation self-energy and rotates it to the NAO basis
using `get_nao_matrix`, whose convention is
`Sigma_NAO = S @ C @ Sigma_KS @ C.conj().T @ S`. The current helper requires
matching KS/NAO dimensions. It then maps matrices to atom-pair orbital blocks
using the basis indices and the configured threshold. It writes:

| Generated file | Content |
| --- | --- |
| `graph_data.npz` | One graph per structure, retaining all complex self-energy frequency samples |
| `graph_data_se_w_real.npz` | One graph per structure/frequency with real self-energy labels |
| `graph_data_se_w_imag.npz` | Matching graphs with imaginary self-energy labels |

These outputs already have separate Hamiltonian and self-energy keys.
`change_graph_w.py` is an alternative splitter for a structure archive;
`migrate_graph_keys.py` is for historical frequency archives, not an additional
required step after new graph generation. `sanitize_h2o_archives.py` records a
historical maintenance operation with a fixed server path and replacement of
canonical archives; it is not a portable CLI. For a new installation, use the
generator and new-file migration commands documented here.

## Serialization and sample fields

NPZ graph archives store a dictionary under the `graph` member, with serialized
PyTorch/PyG objects. Reading requires the compatible graph environment, for example:

```python
import numpy as np

with np.load("graph_data_se_w_real.npz", allow_pickle=True) as archive:
    graphs = archive["graph"].item()
```

Use this only for trusted archives. This format is distinct from a numeric-only
NPZ. The split water generator uses keys such as `0_freq_0`, with the structure
ID before `_freq_` and the frequency index after it.

For a frequency-split graph with `N` atoms, `E` directed off-site edges and
`M = nao_max`, the main fields are:

| Fields | Shape / meaning |
| --- | --- |
| `z`, `pos` | Atomic numbers `[N]` and positions `[N, 3]` in Bohr |
| `cell`, `nbr_shift`, `cell_shift` | Cell and edge shift metadata; spatial shifts use Bohr |
| `edge_index`, `inv_edge_idx` | Connectivity `[2, E]` and reverse-edge mapping |
| `Hon`, `Hoff` | Static Hamiltonian, `[N, M*M]` and `[E, M*M]`, in Ha |
| `SEon`, `SEoff` | Selected real or imaginary correlation self-energy component with the same block shapes, in Ha |
| `Son`, `Soff` | Overlap blocks in the corresponding layout |
| `w` | One imaginary-frequency scalar, in Ha |
| `data_type`, `freq_index` | Real/imaginary channel and frequency index written by the splitter |
| `ks_eigenvectors` | KS coefficients retained for the optional KS-diagonal projection loss |

The structure archive has an additional leading frequency dimension on `SEon`
and `SEoff`, complex self-energy values, and `omega_imag` for the whole grid.
`Hon0` and `Hoff0` are absent from newly generated H/SE graphs. Full/concatenated
`hamiltonian` and `self_energy` fields may also be carried by the graph objects;
the separated blocks define the H/SE label families.

Historical QM9/water release graphs used `Hon`/`Hoff` for self-energy and
`Hon0`/`Hoff0` for static H. Convert each component to a new file using
`migrate_graph_keys.py`, as described in [DATASETS.md](DATASETS.md#graph-key-compatibility).
For joint training, pair converted components by graph key:

```bash
python -m HamGNN_v_2_1.data.joint_data \
  --real /path/to/real_current.npz --imag /path/to/imag_current.npz \
  --output /path/to/joint_current.npz
```

Joint graphs share static `Hon`/`Hoff` and carry `SEon_real`, `SEoff_real`,
`SEon_imag`, and `SEoff_imag`. The pairing tool checks matching geometry,
frequency and static fields and records pairing metadata. Preserve all
frequencies of a structure in one train/validation/test partition; grouping
batches is not a substitute for a structure split.

## From trained self-energy to spectra

Graph generation and spectral reconstruction have different inputs and units.
The numeric-only interface [`scripts/continue_spectrum.py`](../scripts/continue_spectrum.py)
expects the following NPZ arrays, all in eV units:

| Array | Meaning |
| --- | --- |
| `omega_imag_eV` | Imaginary frequencies `[nf]` |
| `sigma_iw_eV` | Complex KS-diagonal self-energy `[nf, ns]` |
| `static_eV` | Diagonal `H_KS + Sigma_x - v_xc`, `[ns]` |
| `mu_eV` | Chemical potential scalar in the same energy reference |
| `energy_eV` | Real-axis spectrum evaluation grid `[ne]` |

This interface takes already prepared diagonal numerical inputs; it is not a
direct reader for the released graph archives. Preparing those inputs also
requires predictions/reference matrices, basis information and the static
terms. Continuation fits nonnegative residues and reconstructs the diagonal
Green-function spectrum. Choose `--alpha` and the second-difference
normalization convention for the relevant figure rather than reusing a
coefficient across conventions.

[`paper_postprocess/README.md`](../paper_postprocess/README.md) maps each paper
figure to its script and data requirements. The graph release does not include
production checkpoints or every figure's prediction/cache inputs. Figures
10--11 can be replotted from the bundled small C60 tables; this does not rerun
C60 inference or heavy matrix continuation.
