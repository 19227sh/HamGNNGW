# Paper graph datasets and directory guide

The [graph-data-v1 release](https://github.com/19227sh/HamGNNGW/releases/tag/graph-data-v1)
contains the numerical graph data selected for this paper. It is separate
from the Git code checkout and from the examples inherited from HamGNN. The
release also includes the separate `water_tetramer_ood_v1.tar.gz` asset for
the held-out water-tetramer test.
Original research filenames and stored values have been preserved.

For the separation of source code and downloaded data, see
[PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md). The current FHI-aims water-data
interface and H/SE graph schema are described in [DATA_PIPELINE.md](DATA_PIPELINE.md);
[the post-processing guide](../paper_postprocess/README.md) maps data and results
to the figure scripts.

## Download and verify

Download these Release assets to one directory:

- All 52 volumes, `HamGNNGW-paper-graphs-v1.tar.gz.part-000` through `part-051`.
- `SHA256SUMS`: SHA-256 checksums of the compressed volumes.
- `MANIFEST.json`: dataset summary and the 412 data/metadata file paths and sizes.
- `FILE_CHECKSUMS.json`: SHA-256 checksums of all 414 regular archive members,
  the complete tar stream, and the concatenated gzip stream; also records the
  comparison with 300 original C60 checksums.
- `water_tetramer_ood_v1.tar.gz`: 20 held-out water-tetramer structures with
  per-structure Hamiltonian and real/imaginary self-energy graph archives.

From the code repository root:

```bash
python scripts/extract_paper_graphs.py --parts /path/to/downloaded-assets
```

On Windows, for example:

```powershell
python scripts/extract_paper_graphs.py --parts 'D:\HamGNNGW-data-download'
```

The extraction utility needs only Python's standard library. It verifies every
volume before extraction, streams the gzip members in numeric order, verifies
extracted files against `FILE_CHECKSUMS.json`, and refuses to overwrite existing
data files. It does not deserialize the graph objects. The default destination
is `datasets/paper_graphs/`; override it with `--destination /your/data/path`.
Allow at least 27.6 GB for the extracted files, in addition to the downloaded
compressed volumes. A failed extraction can leave partial files; use a fresh
destination for a retry.

These volumes are consecutive gzip members encoding successive portions of
one tar archive. They must be processed together, not unpacked individually.
An alternative on systems with GNU tools is:

```bash
sha256sum -c SHA256SUMS
mkdir -p /your/empty/data/path
cat HamGNNGW-paper-graphs-v1.tar.gz.part-* | tar -xzf - -C /your/empty/data/path
```

The Python utility additionally checks every extracted member's digest.

## Extracted layout

```text
datasets/paper_graphs/
  README.md                       # tracked download pointer (this code checkout)
  MANIFEST.json                   # archive inventory
  README.txt                      # original packaging note
  test_C60_w/ml_dataset_v1/
    dataset.json
    frequency_grids_Ha.npy
    graph_layout.npz
    structure_split_seed42.npz
    provenance_audit.json
    structures/
      structure_000/ ... structure_099/
        real.npy
        imag.npy
        geometry.npz
        COMPLETE.json
  test_QM9_640/
    graph_data_se_w_real.npz
    graph_data_se_w_imag.npz
  test_H2O_mix_w/mixed_train/data/
    graph_data_real.npz
    graph_data_imag.npz
    mix_manifest.csv
    split_seed20260929_80_10_10.npz
    summary.json
```

There are 412 data/metadata files, totalling 27,514,127,208 bytes, plus two
archive-level metadata files. The uncompressed tar is 27,514,531,840 bytes.

| Dataset | Structures | Frequencies per structure | Graph samples per real/imaginary component | Files | Stored data bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C60 | 100 | 32 | 3,200 | 405 | 18,064,506,872 |
| QM9 | 150 | 32 | 4,800 | 2 | 6,114,735,914 |
| Water clusters | 300 | 32 | 9,600 | 5 | 3,334,884,422 |
| Water tetramer OOD | 20 | 32 | 640 | 60 graph files | 1,042,228,820 |

## C60

`test_C60_w/ml_dataset_v1/` stores the correlation self-energy **Sigma_c in
the NAO basis; exact exchange is excluded**. Values are in Hartree and
coordinates in Bohr. Each structure has float32 `real.npy` and `imag.npy`
arrays of shape `[32, 3600, 196]`: 32 frequencies, 3,600 atom-pair blocks,
and flattened 14-by-14 orbital blocks. `geometry.npz` contains the per-structure
geometry, while `graph_layout.npz` describes the shared block/edge layout
(3,540 off-site edges). `frequency_grids_Ha.npy` stores the frequency grids.
The recorded frequency range is 0.0007891029849505 to 85.43823907660996 Ha.

`structure_split_seed42.npz` records the 80/10/10 structure split.
`COMPLETE.json` files record per-structure checksums and conversion metadata;
`provenance_audit.json` records the original conversion audit. The release
verification compares all 300 `real.npy`/`imag.npy`/`geometry.npz` digests
with the original `COMPLETE.json` records.

The metadata's format label mentions a lazy PyG adapter from the research
workflow. This data-only archive does not include that adapter. The current
`config_examples/benchmarks/c60.yaml` expects a compatible `graph_data.npz`;
pointing it directly at these arrays is insufficient. An array-to-graph reader
or conversion step is required before using this layout with that template.

## QM9

`test_QM9_640/graph_data_se_w_real.npz` and
`graph_data_se_w_imag.npz` are the original real/imaginary graph archives for
150 structures, with 32 frequency samples per structure. Each file is
3,057,367,957 bytes. The archives contain serialized graph dictionaries,
not just ordinary dense NumPy arrays; loading them requires the compatible
PyTorch/PyG environment used by the graph workflow.

The two-file selection does **not** include an independently identified
paper A2 split file. Do not infer a paper split or seed from the filenames,
or substitute a different experiment's split. Keep all frequencies from one
structure together when making a split, and preserve graph-order mappings.

## Water clusters

`test_H2O_mix_w/mixed_train/data/` contains 100 water monomers, 100 dimers
and 100 trimers. The two graph archives contain the real and imaginary
components (9,600 frequency-labelled samples per component), each occupying
1,667,399,217 bytes. `mix_manifest.csv` records the mixture inventory;
`summary.json` describes counts. `split_seed20260929_80_10_10.npz` records
80/10/10 structures per cluster size: 240/30/30 structures overall.

The separate `water_tetramer_ood_v1.tar.gz` asset contains structures 0--19
of the held-out `(H2O)4` out-of-distribution test. Each structure has
`graph_data.npz`, `graph_data_se_w_real.npz`, and
`graph_data_se_w_imag.npz`, with 32 imaginary-frequency samples. These
structures were not used for training or validation. Extract it independently
from the main 52-volume archive and verify `MANIFEST.json` and `SHA256SUMS`.

## Graph-key compatibility

The current code separates static Hamiltonian and self-energy fields:

| Meaning | Current graph fields | Historical frequency graph fields |
| --- | --- | --- |
| Static Hamiltonian | `Hon`, `Hoff` | `Hon0`, `Hoff0` |
| Frequency-dependent self-energy | `SEon`, `SEoff` | `Hon`, `Hoff` |
| Frequency | `w` | `w` |

The historical QM9/water archives are preserved rather than rewritten for
release. Use the existing migration tool on each real/imaginary NPZ before
training with the current H/SE interface. For example:

```bash
python datasets/H2O_w/migrate_graph_keys.py \
  datasets/paper_graphs/test_QM9_640/graph_data_se_w_real.npz \
  /your/new/data/path/qm9_real_current_keys.npz
```

Run the same conversion for the imaginary component and, as needed, the water
archives. The script also accepts already separated H/SE keys, removes
`Hon0`/`Hoff0`, and writes to a new output file. It needs NumPy, PyTorch and the
compatible graph-object libraries; it may need substantial RAM because it
loads a full graph dictionary. Only load pickle-backed NPZ files from trusted
sources. This migration tool does not handle the C60 per-structure NPY layout.
Select `setup.training_target: self_energy` for self-energy training.

## Paper additions versus upstream HamGNN

| Location | Role |
| --- | --- |
| `datasets/paper_graphs/` | Downloaded paper production data; excluded from Git history |
| `datasets/H2O_w/` | Research graph preparation and key migration utilities |
| `scripts/`, `config_examples/`, `paper_postprocess/` | Research validation, configuration and article postprocessing workflows |
| `validation/fixtures/` | Tiny smoke fixture, separate from the paper datasets |
| `HamGNN_v_2_1/` | Upstream-derived model/training code with HamGNNGW modifications |
| `Uni-HamGNN/`, `band_cal_parallel/`, `utils_abacus/`, `utils_openmx/`, `utils_siesta/` | Retained upstream workflows; not the downloaded paper data |

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for software attribution.
This layout description is not a new software-license grant for upstream code.

## Scope

This release supplies graph datasets and essential geometry/split/provenance
metadata. It includes graph self-energy labels for training and evaluation.
It does not contain production model checkpoints, raw `real_tot`/`imag_tot`
directories, original dense calculation output files, FHI-aims source code,
executables or basis files. It is not by itself a complete trained-model
inference bundle or an assertion that every paper result can be reproduced
with the present benchmark templates. A separate Zenodo deposit and DOI have
not been created by this GitHub upload.
