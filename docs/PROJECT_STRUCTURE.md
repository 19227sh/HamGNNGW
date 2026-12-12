# Project structure

The repository separates the modified research package, the paper data release, and code retained from upstream HamGNN. The large numerical archives are intentionally distributed through the GitHub Release rather than committed to the source history.

```text
HamGNNGW/
├── HamGNN_v_2_1/               # modified core package
│   ├── config/                 # configuration parsing and training-target selection
│   ├── data/                   # graph loading, batching, and structure-aware splits
│   ├── models/                 # equivariant representations and output networks
│   ├── nn/                     # neural-network building blocks
│   ├── physics/                # matrix, k-point and Clebsch-Gordan helpers
│   ├── toolbox/                # bundled model components and upstream utilities
│   ├── utils/                  # frequency basis, losses and runtime utilities
│   └── main.py                 # training/testing entry point (HamGNN2.0)
├── config_examples/             # H/SE, frequency-basis, and benchmark templates
│   ├── frequency_basis/         # frequency-conditioned self-energy examples
│   ├── benchmarks/              # C60, QM9, and water benchmark settings
│   ├── V1.0/                    # retained upstream-style templates
│   └── V2.x/                    # retained upstream-style templates
├── datasets/
│   ├── H2O_w/                  # FHI-aims water-data generation and H/SE key migration
│   └── paper_graphs/            # extraction destination for the separate graph-data release
├── paper_postprocess/           # continuation, NNLS, spectra, validation, and figure scripts
│   ├── common/                 # shared continuation and numerical helpers
│   ├── c60/                    # C60 plotting and saved-table utilities
│   ├── fig02_training_loss/    # training-loss plots
│   ├── fig03_h2o_spectra/      # water spectra and selected Figure 3 settings
│   ├── fig04_h2o_trace/        # water self-energy trace comparisons
│   ├── fig05_h2o_mix_structure04/          # water-cluster structure/helpers
│   ├── fig05_h2o_mix_spectrum_structure04/ # water-cluster spectra
│   ├── fig06_qm9_ridge_spectra/            # uniform 15-structure comparisons
│   ├── fig07_qm9_structural_formula_spectra/ # QM9 structures and spectra
│   ├── fig08_qm9_frequency_error/         # frequency-resolved error plots
│   ├── fig09_qm9_error_heatmap/           # matrix/error heatmaps
│   ├── continuation.py         # reusable residue fit and spectrum functions
│   └── figure_entries.json     # authoritative Figure 2-11 entry selection
├── scripts/                    # smoke tests, data extraction, splits, and figure runner
├── validation/                 # tiny CPU fixtures and validation helpers
├── docs/                       # installation, data, reproducibility, and project guides
├── Uni-HamGNN/                 # upstream-retained universal-model workflow
├── band_cal_parallel/          # upstream-retained band-calculation tools
├── utils_abacus/               # upstream ABACUS utilities
├── utils_openmx/               # upstream OpenMX utilities
├── utils_siesta/               # upstream SIESTA/HONPAS utilities
├── third_party/                # third-party license texts and provenance records
├── LICENSE                     # repository license
├── THIRD_PARTY_NOTICES.md      # upstream and third-party attribution
└── README.md                   # project entry point
```

## What belongs where

`HamGNN_v_2_1/` is the executable package used by the current H/SE training interface. The graph schema is documented in [`DATA_PIPELINE.md`](DATA_PIPELINE.md), and the self-energy configuration fragment is [`config_examples/frequency_basis/config_self_energy_interface.yaml`](../config_examples/frequency_basis/config_self_energy_interface.yaml). The [benchmark notes](../config_examples/benchmarks/README.md) explain which templates require adaptation rather than reproducing a historical production run directly.

`datasets/H2O_w/` contains scripts that transform licensed FHI-aims/ELSI outputs into graph archives. It does not contain FHI-aims source code, executables, basis files, or the full raw calculation directories.

`paper_postprocess/` contains code for the post-training research workflow. It is separate from the model package so that continuation, NNLS, spectral reconstruction, and plotting can be inspected or rerun independently.

`datasets/paper_graphs/` is a local extraction target. The production C60, QM9, and water graph archives are downloaded from the [`graph-data-v1` release](https://github.com/19227sh/HamGNNGW/releases/tag/graph-data-v1), not stored in Git. The release also contains manifests and checksums, including the separate `water_tetramer_ood_v1.tar.gz` asset for the held-out tetramer test.

The upstream-retained directories are kept for attribution, compatibility, and historical workflows. They are not required to understand the new self-energy interface and are not a substitute for the research-specific documentation above.

## Paper data tree after download

The following numerical files come from the separate Release, rather than the
source checkout. They retain their research directory names:

```text
datasets/paper_graphs/
├── MANIFEST.json                         : Inventory of the released files
├── README.txt                            : Original archive packaging note
├── test_C60_w/ml_dataset_v1/
│   ├── dataset.json                      : C60 format and provenance metadata
│   ├── graph_layout.npz                  : Shared atom-pair/orbital layout
│   ├── frequency_grids_Ha.npy            : Imaginary frequencies in Ha
│   ├── structure_split_seed42.npz        : C60 structure partition
│   ├── provenance_audit.json             : Conversion provenance audit
│   └── structures/
│       ├── structure_000/                : One C60 structure
│       │   ├── real.npy                  : Real correlation self-energy
│       │   ├── imag.npy                  : Imaginary correlation self-energy
│       │   ├── geometry.npz              : Geometry
│       │   └── COMPLETE.json             : Conversion/checksum metadata
│       └── ... structure_099/            : 100 structures in total
├── test_QM9_640/
│   ├── graph_data_se_w_real.npz           : QM9 real-component graphs
│   └── graph_data_se_w_imag.npz           : QM9 imaginary-component graphs
└── test_H2O_mix_w/mixed_train/data/
    ├── graph_data_real.npz                : Water-cluster real graphs
    ├── graph_data_imag.npz                : Water-cluster imaginary graphs
    ├── mix_manifest.csv                  : Monomer/dimer/trimer inventory
    ├── split_seed20260929_80_10_10.npz     : Structure partition
    └── summary.json                      : Counts and dataset summary
```

`SHA256SUMS` and `FILE_CHECKSUMS.json` are companion download assets used by
`scripts/extract_paper_graphs.py` for verification. The tracked
`datasets/paper_graphs/README.md` is only a download pointer. Detailed counts,
sizes, splits and format compatibility are in [DATASETS.md](DATASETS.md).

## Data flow

```text
FHI-aims/ELSI outputs
    -> datasets/H2O_w/
    -> H/SE graph archives
    -> HamGNN_v_2_1/ self-energy training
    -> paper_postprocess/ continuation and NNLS
    -> reconstructed spectra and paper figures
```
