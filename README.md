# HamGNNGW: frequency-conditioned self-energy learning

HamGNNGW is the research version of HamGNN used in this work. It keeps the upstream equivariant Hamiltonian-learning implementation as its foundation, while adding a direct self-energy training path, FHI-aims graph-data preparation, and the continuation/spectrum workflows used for the paper. The upstream HamGNN theory and implementation should be cited separately; this repository documents the research-specific changes and the associated paper data.

## Project scope

This version supports two supervised targets selected in the configuration:

```yaml
setup:
  training_target: self_energy   # hamiltonian | self_energy
```

- `hamiltonian` trains the static Hamiltonian using `Hon` and `Hoff`.
- `self_energy` trains the frequency-dependent correlation self-energy using `SEon` and `SEoff`. The static Hamiltonian remains in `Hon` and `Hoff`, and `w` stores the imaginary frequency used by the frequency-conditioned network.

The legacy `Hon0` and `Hoff0` fields are not used in the current H/SE graph format. Frequency enters either through the representation embedding or through the frequency-basis output; Hamiltonian mode disables both frequency paths. The self-energy configuration fragment is [`config_examples/frequency_basis/config_self_energy_interface.yaml`](config_examples/frequency_basis/config_self_energy_interface.yaml); merge it into a complete configuration before training. The existing KS-diagonal auxiliary loss (`ks_diagonal_mae`) is off unless explicitly included/enabled in `losses_metrics.losses`; its coefficient is `loss_weight`. See the [benchmark notes](config_examples/benchmarks/README.md).

## What was added for this study

Relative to the upstream HamGNN workflow, this repository adds:

1. a single interface for choosing Hamiltonian or self-energy training;
2. frequency conditioning and frequency-basis output options for self-energy graphs;
3. conversion of FHI-aims/ELSI outputs into graph archives with the current `H`/`SE` keys;
4. structure-aware splitting and small CPU validation for both targets;
5. analytic continuation, NNLS, spectral reconstruction, and the paper figure scripts.

The core model remains in [`HamGNN_v_2_1/`](HamGNN_v_2_1/). The research additions are kept in the configuration, data-preparation, validation, and post-processing directories described below.

## FHI-aims interface and data generation

The data-generation path is:

```text
FHI-aims calculation (licensed external software)
        |
        |  static H, overlap/KS information,
        |  frequency-grid correlation self-energy CSC matrices
        v
datasets/H2O_w/generate_graph_data_parallel.py
        |
        v
real/imaginary graph archives with structure and frequency metadata
        |
        v
current H/SE graph schema -> HamGNNGW self-energy training
        |
        v
paper_postprocess/ (continuation, NNLS, spectra, figures)
```

[`datasets/H2O_w/`](datasets/H2O_w/) implements the water-data interface: it reads FHI-aims/ELSI outputs, rotates the correlation self-energy from the KS basis to the NAO basis, and writes structure graphs plus real/imaginary frequency-split NPZ archives. These newly generated archives already use the current keys. `change_graph_w.py` provides a separate frequency-splitting utility; `migrate_graph_keys.py` converts historical archives.

The default matrix sparsity threshold is `1e-8` Ha. See [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) for exact expected input filenames, configuration, commands, serialization, block shapes, units, and the additional exchange/XC inputs used for spectra. The interface processes exported calculation results; it does not run FHI-aims or redistribute its source, executables, or basis files.

## Graph data format

Each graph contains the atomic structure and the block-sparse orbital graph. In the current H/SE representation:

| Meaning | Current fields |
| --- | --- |
| Static Hamiltonian | `Hon`, `Hoff` |
| Frequency-dependent self-energy | `SEon`, `SEoff` |
| Imaginary frequency | `w` |
| Structure and orbital-block graph | `z`, `pos`, `edge_index`, `inv_edge_idx`, and shift/cell metadata |
| Overlap / optional KS projection data | `Son`, `Soff`, `ks_eigenvectors` |

NPZ archives contain a `graph` dictionary of serialized graph objects. A frequency-split sample has a `STRUCTURE_freq_INDEX` key, on-site blocks of shape `[N_atoms, nao_max**2]`, off-site blocks of shape `[N_edges, nao_max**2]`, and one frequency `w`. Paired graphs use `SEon_real`/`SEoff_real` and `SEon_imag`/`SEoff_imag`. Hamiltonian/self-energy values and frequencies retain Hartree units, and positions use Bohr. All frequencies belonging to one structure must stay in the same split. [The data guide](docs/DATASETS.md#graph-key-compatibility) explains migration of the historical QM9/water archives. C60 uses a different per-structure array layout, described below.

## Post-processing and figures

[`paper_postprocess/`](paper_postprocess/) contains the research scripts used after model prediction:

- causal/analytic continuation of imaginary-axis self-energy;
- non-negative least-squares (NNLS) solves and regularization scans;
- quasiparticle and spectral reconstruction;
- the selected Figure 2--11 scripts, previews, validation tables, and plotting helpers.

Use [`scripts/run_paper_figure.py`](scripts/run_paper_figure.py) to list or execute a selected figure entry. The current Figure 3 and Figure 5 workflows use the `[-365, 300]` eV support with 0.1 eV spacing. Their regularization conventions are documented in [`paper_postprocess/README.md`](paper_postprocess/README.md). Numerical production inputs are distributed separately from the code.

## Code, paper data, and upstream content

The repository is deliberately split into three layers:

- **Research code package:** `HamGNN_v_2_1/`, `config_examples/`, `datasets/H2O_w/`, `paper_postprocess/`, `scripts/`, and `validation/`.
- **Paper graph data:** distributed through the separate [`graph-data-v1` GitHub Release](https://github.com/19227sh/HamGNNGW/releases/tag/graph-data-v1), then extracted under `datasets/paper_graphs/`. It contains the selected C60, QM9, water-cluster graph archives, and the separate `water_tetramer_ood_v1.tar.gz` asset for the held-out tetramer test, plus manifests and checksums; it is not committed to Git.
- **Upstream-retained material:** `Uni-HamGNN/`, `band_cal_parallel/`, `utils_abacus/`, `utils_openmx/`, and `utils_siesta/`. These directories are retained for provenance and compatibility and are not the location of the paper graph release.

The following paths are relative to `datasets/paper_graphs/` **after extraction**:

| Dataset | Structures / frequencies | Downloaded directory and contents | Preparation / post-processing |
| --- | --- | --- | --- |
| C60 | 100 / 32 each | `test_C60_w/ml_dataset_v1/`: per-structure `real.npy`, `imag.npy`, `geometry.npz`; shared layout, frequency grids, split and provenance | Array-to-graph adapter required for the current training loader; `paper_postprocess/c60/` plots Figures 10--11 from bundled result tables |
| QM9 | 150 / 32 each | `test_QM9_640/`: real/imaginary NPZ graph archives | `datasets/H2O_w/migrate_graph_keys.py` converts stored keys; `paper_postprocess/fig06_*` through `fig09_*` contain the spectrum and error-analysis workflows |
| Water clusters | 300 / 32 each; 100 structures per cluster size | `test_H2O_mix_w/mixed_train/data/`: monomer/dimer/trimer real/imaginary graph archives, mixture inventory and structure split | `datasets/H2O_w/` generates and migrates water graphs; `paper_postprocess/fig03_*` through `fig05_*` cover spectra/trace analysis |
| Water tetramer OOD | 20 / 32 each | `water_tetramer_ood_v1.tar.gz`: per-structure Hamiltonian and real/imaginary self-energy graph archives | Held out from training and validation; use for the out-of-distribution evaluation |

Download all 52 numbered volumes plus `SHA256SUMS`, `MANIFEST.json`, and `FILE_CHECKSUMS.json` from the release, then verify and extract them:

```bash
python scripts/extract_paper_graphs.py --parts /path/to/downloaded-assets
```

See [`docs/DATASETS.md`](docs/DATASETS.md) for file sizes, layouts and split provenance. The graph release includes self-energy training/evaluation labels. Raw dense calculation files, `real_tot`/`imag_tot`, and production checkpoints are not included. Graph archives do not replace the prediction outputs, KS/static quantities and caches required by individual figure scripts; those inputs are described in the [post-processing guide](paper_postprocess/README.md).

## Repository structure

```text
HamGNNGW/
├── HamGNN_v_2_1/          : Modified network, graph loader and training package
│   ├── config/           : H/SE target selection and configuration parsing
│   ├── data/             : Graph loading, channel pairing and batching
│   ├── models/           : Equivariant networks and self-energy output
│   ├── nn/               : Neural-network building blocks
│   └── utils/            : Frequency basis, losses and shared helpers
├── config_examples/      : Self-energy and benchmark configuration templates
├── datasets/
│   ├── H2O_w/            : FHI-aims parsing and graph-generation scripts
│   └── paper_graphs/     : Downloaded production data; separate Release assets
├── paper_postprocess/    : Continuation, NNLS, spectra and paper figure scripts
├── scripts/              : Data extraction, splitting, figure runner and checks
├── validation/           : Tiny validation fixtures and recorded reports
├── docs/                 : Installation, data format and reproduction guides
├── third_party/          : License texts and source provenance
├── Uni-HamGNN/           : Retained upstream workflow
├── band_cal_parallel/    : Retained upstream band tools
├── utils_abacus/         : Retained upstream ABACUS interface
├── utils_openmx/         : Retained upstream OpenMX interface
└── utils_siesta/         : Retained upstream SIESTA/HONPAS interface
```

The core subtree above is abbreviated. See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for the full directory guide and the separate extracted-data tree.

## Quick start

Create an environment with a PyTorch/PyTorch-Geometric stack compatible with the target machine, install the research dependencies, and run the bundled CPU smoke test:

```bash
python -m pip install 'pip<24.1'
python -m pip install -r requirements/research.txt
python -m pip install -e . --no-deps
python scripts/smoke_training_targets.py
```

The smoke test uses a tiny fixture and checks that both Hamiltonian and self-energy targets run, that losses and gradients are finite, and that only the self-energy path responds to a frequency change. It is a runtime check, not a scientific accuracy or convergence test. See [`docs/INSTALLATION.md`](docs/INSTALLATION.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for environment and data boundaries.

## Upstream reference, attribution, and license

This project is derived from [HamGNN](https://github.com/QuantumLab-ZY/HamGNN). For the underlying equivariant Hamiltonian-learning method, cite [*Transferable equivariant graph neural networks for the Hamiltonians of molecules and solids*](https://doi.org/10.1038/s41524-023-01130-4). For this self-energy extension, see the associated article in [`CITATION.cff`](CITATION.cff). The upstream [documentation](https://hamgnn.readthedocs.io/en/latest/) describes its general Hamiltonian workflows.

Modification and third-party provenance are recorded in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSES_AND_ATTRIBUTION.md`](LICENSES_AND_ATTRIBUTION.md). The root [`LICENSE`](LICENSE) contains the inherited GPLv3 text, and the upstream maintainers have confirmed the applicable grant as GPL-3.0-or-later. The graph-data release is separate from a tagged software release; no Zenodo DOI has been assigned by this upload.
