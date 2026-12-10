# Water graph conversion

These Python scripts read FHI-aims/ELSI output matrices produced by a licensed
installation. No FHI-aims source or species/basis definition is included.
`graph_data_gen_fhi_aims.yaml` selects output/input directories and filenames;
set `fhi_aims_out_path` to your output-directory glob before running:

```bash
python datasets/H2O_w/generate_graph_data_parallel.py --help
```

Use the converter's `--config`, `--workers`, and output options displayed by
that command. Start with one structure and one worker. Required matrix
filenames are defined in `utilsaims.py:FN_FORMATS`: static H, S, KS eigenvectors,
DFT XC, exact exchange and per-frequency correlation self-energy CSC matrices,
along with `geometry.in`, calculation output and frequency-grid metadata.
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
in the same partition. Production graph archives and logs remain local and
are excluded by `.gitignore`. The two-sample fixture is only a runtime check;
it is not an independent train/validation/test scientific evaluation dataset.
