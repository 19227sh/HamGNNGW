# Paper continuation and plotting sources

`figure_entries.json` selects the current Figure 2–9 entry points. The original
relative hierarchy is retained for helper imports, and `source_manifest.json`
records hashes before portability edits. Numeric inputs live in a separate
data package and must be restored to the corresponding relative `data/` and
saved-result paths. No full matrices, checkpoints, or basis files are included.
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
included. Heavy C60 matrix-to-spectrum regeneration belongs with the separate
data release and is not validated by the bundled synthetic continuation check.
