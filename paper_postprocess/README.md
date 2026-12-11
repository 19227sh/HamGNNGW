# Paper continuation and plotting sources

`figure_entries.json` selects the current Figure 2–11 entry points. The original
relative hierarchy is retained for helper imports, and `source_manifest.json`
records hashes before portability edits. Required production numeric inputs
must be supplied at the corresponding relative `data/` and saved-result paths.
The graph-data Release supplies training/evaluation graphs, not all prediction
outputs, static spectrum inputs, or figure caches. No production checkpoints
or FHI-aims basis files are included in this source directory.
Some scripts import historical helpers; those are dependencies, not alternative
current figure selections. `common/causal_spectral_continuation.py` is an older
general implementation; final selected entries override its settings.

Install `requirements/postprocess.txt`. Figure 3 and Figure 5 use [-365,300] eV
support and 0.1 eV spacing. Figure 3 uses alpha=10 with unscaled D2, while
Figure 5 uses alpha=0.01 with D2/(0.1 eV)^2. Do not interchange coefficients.
The selected Figure 6 recomputes all 15 structures for all three methods.

Use `python scripts/run_paper_figure.py --list` to inspect entry points and
`--figure N --data-root PATH --output-root PATH --execute` to execute a selected
entry in a fresh work directory. The data root must be a curated shareable
figure-data tree with the original relative paths. Missing matrices or caches
are errors; the runner does not download or manufacture research results.

Figure 10–11 portable scripts are in `c60/`; their small plotted tables are
included. Heavy C60 matrix-to-spectrum regeneration belongs with the research
workflow and is not validated by the bundled synthetic continuation check.

## Figures, scripts and input data

The paths below are relative to `paper_postprocess/`. They are the entries
selected by `figure_entries.json`; other scripts in the tree are helpers or
historical calculations rather than additional final figure selections.

| Figure | Selected entry | Required data/results |
| --- | --- | --- |
| 2 | `fig02_training_loss/scripts/plot_fig02_final.py` | Saved training-loss histories |
| 3 | `fig03_h2o_spectra/preview_support_m365_p300_current_parameters_20261207/generate_preview.py` | Water reference/predicted self-energies and spectral inputs used by the source workflow |
| 4 | `fig04_h2o_trace/build_combined_real_imag_trace20.py` | Water real/imaginary trace comparison inputs |
| 5 | `fig05_h2o_mix_spectrum_structure04/preview_support_m365_p300_current_parameters_20261207/generate_fig05_deltaE0p1.py` | Selected water-cluster structure and its reference/predicted spectral inputs |
| 6 | `fig06_qm9_ridge_spectra/recompute_uniform15_d0p1_support_m365_p300_20261207/recompute_uniform15.py` | All 15 QM9 test structures' inputs for the three comparison methods |
| 7 | `fig07_qm9_structural_formula_spectra/final_deltaE0p1_alpha1000_poles_m365_p300/plot_final.py` | Selected QM9 structures and the spectral workflow's numeric results |
| 8 | `fig08_qm9_frequency_error/scripts/plot_fig08_a2_vs_fixed.py` | Saved QM9 frequency-resolved error inputs for conditioned/fixed-frequency comparisons |
| 9 | `fig09_qm9_error_heatmap/scripts/plot_fig09_a2_vs_fixed.py` | Saved QM9 matrix/error inputs for the heatmap comparison |
| 10 | `c60/plot_fig10.py` | Bundled C60 tables under `c60/plot_tables/` |
| 11 | `c60/plot_fig11.py` | Bundled C60 tables under `c60/plot_tables/` |

Inspect a script's data paths and restore its dependencies in a curated data
tree before execution. Figure 10–11 table replotting is available from the
source checkout; graph-data availability alone does not establish a complete
inference-to-figure run for the other entries.

## Shared continuation interface

`continuation.py` implements the reusable nonnegative residue fit and diagonal
spectrum reconstruction. At the repository root,
`scripts/continue_spectrum.py` provides a numeric-only NPZ interface, and
`scripts/test_continuation.py` checks the small synthetic problem against
SciPy NNLS and checks the spectral sign/causality conditions. Input arrays
and units are described in
[`docs/DATA_PIPELINE.md`](../docs/DATA_PIPELINE.md#from-trained-self-energy-to-spectra).

Production graph layouts and download instructions are in
[`docs/DATASETS.md`](../docs/DATASETS.md); the complete directory map is in
[`docs/PROJECT_STRUCTURE.md`](../docs/PROJECT_STRUCTURE.md).
