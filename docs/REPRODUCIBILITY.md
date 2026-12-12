# Data and reproduction boundary

This repository documents the modified research workflow described in
[`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md): the H/SE training package,
FHI-aims graph conversion scripts, example configurations, a two-graph smoke
fixture, and the paper's continuation and figure-generation sources.

Production graph data, including training labels and the held-out water-tetramer
OOD graph data, are distributed separately in the `graph-data-v1` GitHub Release;
see [DATASETS.md](DATASETS.md). They are
not stored in Git history. Original `real_tot`/`imag_tot` directories, raw dense
calculation outputs, model checkpoints, FHI-aims source code and FHI-aims
basis files are not included in that release. The figure-source map is in
[`figures/README.md`](figures/README.md) and the script/data mapping is in
[`paper_postprocess/README.md`](../paper_postprocess/README.md). Production
prediction outputs and some figure-specific inputs/caches are not included in
the graph release; they must be supplied from the research results or
regenerated with the required model and electronic-structure inputs.
The graph release is not a complete inference/reproduction bundle:
production checkpoints and a direct C60 array-to-loader adapter are not included.

The source package, paper graph archives, and upstream-retained directories are
separate by design. The package and post-processing scripts are versioned in
Git; the selected C60, QM9, water-cluster, and water-tetramer graph archives are
downloaded from the `graph-data-v1` release and extracted under
`datasets/paper_graphs/` or the tetramer asset's own directory.

## Training targets and graph fields

Select the supervised object with `setup.training_target`:

- `hamiltonian`: labels use `Hon` and `Hoff`.
- `self_energy`: frequency-dependent labels use `SEon` and `SEoff`; `Hon` and
  `Hoff` retain the static Hamiltonian values, and `w` carries the imaginary
  frequency.

`Hon0` and `Hoff0` are obsolete fields. The self-energy example at
`config_examples/frequency_basis/config_self_energy_interface.yaml` is a
configuration fragment to merge into a full model/training configuration. Current
KS auxiliary losses operate on KS-diagonal quantities; this scope does not
implement a full-matrix KS auxiliary loss.

## Water graph generation

The starting files are under `datasets/H2O_w/`; the input filenames, generation
command, KS-to-NAO rotation, units and graph serialization are described in
[`DATA_PIPELINE.md`](DATA_PIPELINE.md). The graph converter
reads user-provided FHI-aims outputs and writes large generated NPZ archives;
those archives are excluded from Git history and selected production datasets
are supplied as Release assets. FHI-aims executables/source and basis
files are not redistributed here. Review paths and Slurm settings in the
sample server scripts before running them on another system.

## Validation

Run `python scripts/smoke_training_targets.py` from the repository root. It
uses a bundled two-graph fixture for a tiny CPU training step on both targets,
checks finite loss and gradients, verifies that `Hon` is unchanged, and checks
that only the self-energy model responds to a frequency change. The validation
report is generated locally and should be reviewed before inclusion in a
release archive. Passing this small check does not establish scientific
accuracy, convergence, or clean-machine installation on every platform.

The available research-server environment passed the smoke test without
modifying its virtual environment. See `docs/INSTALLATION.md` for dependency
notes and the limits of the environment record.

## Citation and release status

The software metadata points at `https://github.com/19227sh/HamGNNGW`. Cite the
associated article listed in `CITATION.cff`. Add a software archive DOI only
after that release has actually been deposited. The code has not been uploaded
as a tagged v1.0 release as part of this preparation.

Before making a public release, complete the third-party license audit in
`LICENSES_AND_ATTRIBUTION.md`, then review `docs/RELEASE_CHECKLIST.md`.
