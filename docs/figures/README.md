# Paper figures and continuation

The source code is under `paper_postprocess/`; `figure_entries.json` selects
the latest Figure 2–11 entries. `source_manifest.json` retains original source
hashes before portability edits. Small final C60 plotted tables are included;
large numeric inputs for the other figures must be supplied from the research
results or regenerated with the required model and calculation inputs. The
graph-data Release contains training/evaluation graphs, not all figure inputs.
See the [figure-to-script table](../../paper_postprocess/README.md#figures-scripts-and-input-data)
and [data pipeline](../DATA_PIPELINE.md#from-trained-self-energy-to-spectra).

List entries with `python scripts/run_paper_figure.py --list`. Execute an entry
against an appropriately curated data tree in a fresh work directory:

```bash
python scripts/run_paper_figure.py --figure 3 --data-root /path/to/figure_data --output-root /path/to/new_work --execute
```

The runner copies data and scripts to the new work directory, preserving the
relative research-source hierarchy. This can take space when large matrices
are supplied. No original data is modified. Missing input files or caches are
reported as errors. The selected scripts do not provide a data download URL:
the data record DOI has not yet been assigned.

Figures 3 and 5 use poles [-365,300] eV with 0.1 eV spacing. Figure 3 uses an
unscaled second-difference penalty coefficient 10; Figure 5 uses coefficient
0.01 on the grid-normalized D2/(0.1 eV)^2. Figure 6 selects the later uniform
15-structure recomputation for all three methods; an imported earlier helper
retains historical comments about the superseded partial calculation.

`scripts/continue_spectrum.py` exposes a numeric-only NPZ interface to the
weighted nonnegative continuation and diagonal Green function. All inputs are
in eV: imaginary frequencies, diagonal self-energies, static diagonal
H_KS+Sigma_x-v_xc, chemical potential and real-axis energy grid. Explicitly
choose `--alpha` and optionally `--grid-normalized`; the two conventions must
not be interchanged. `scripts/test_continuation.py` compares the sparse QP
against SciPy NNLS on a small problem and checks causality and spectrum sign.

Figure 10 and 11 can be replotted directly from the included small final
tables using `python paper_postprocess/c60/plot_fig10.py` and
`python paper_postprocess/c60/plot_fig11.py`. These replot saved research
results; they do not rerun production inference or heavy C60 continuation.
The full Figure 2–9 workflows have not been re-executed in this preparation.
