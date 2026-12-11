# Water graph conversion

For exact input filenames, the KS-to-NAO conversion, generation commands,
NPZ serialization, field shapes and the connection to spectra, see
[`docs/DATA_PIPELINE.md`](../../docs/DATA_PIPELINE.md). This directory contains
preparation scripts; the released production graphs are downloaded separately
under `datasets/paper_graphs/` as described in
[`docs/DATASETS.md`](../../docs/DATASETS.md).

These Python scripts read FHI-aims/ELSI output matrices produced by a licensed
installation. No FHI-aims source or species/basis definition is included.
`graph_data_gen_fhi_aims.yaml` selects output/input directories and filenames;
set `fhi_aims_out_path` to your output-directory glob before running:

```bash
python datasets/H2O_w/generate_graph_data_parallel.py --help
```

Use the converter's `--config`, `--workers`, and `--split-workers` options;
set the output directory using `graph_data_save_path` in the YAML.
Start with one structure and one worker. Required matrix
filenames are defined in `utilsaims.py:FN_FORMATS`: static H, S, KS eigenvectors,
and per-frequency correlation self-energy CSC matrices, along with
`geometry.in`, `control.in`, `basis-indices.out`, calculation output and
frequency-grid metadata. The helper also defines DFT XC and exact-exchange
filenames for the spectral workflow; the water graph reader itself loads
H, S, C and correlation self-energy from `matrix_data.tar.gz`.
The default sparsity threshold is 1e-8 Ha. Generation settings here do not
replace the full electronic-structure calculation protocol in the paper.

`change_graph_w.py` expands each structure into real/imaginary frequency graphs
with `w` in the source Hartree units. Matrix labels are also in source Hartree
units; the sample MAE weight 27.211 converts the loss scale to eV. `Hon`/`Hoff`
are static H, `SEon`/`SEoff` are self-energy, and no Hon0/Hoff0 is retained.
`migrate_graph_keys.py INPUT OUTPUT` supports legacy graphs and writes a new
archive without replacing its input. Pair channels using
`python -m HamGNN_v_2_1.data.joint_data --help`; joint graphs carry
SEon_real/SEoff_real and SEon_imag/SEoff_imag.

Use `scripts/make_structure_split.py` to keep all frequencies of one structure
in the same partition. Production graph archives are Release assets rather than
Git source files; generated files and logs are excluded by `.gitignore`.
The two-sample fixture is only a runtime check;
it is not an independent train/validation/test scientific evaluation dataset.
