# Installation and tested environment

Use Python 3.9 on Linux as the reference platform. This branch uses the
PyTorch Lightning 1.x trainer API. Install PyTorch 2.5.1 for the intended CPU
or CUDA hardware, then the matching torch-scatter/torch-sparse wheels from
the official PyG wheel index. Install the remaining dependencies with:

```bash
python -m pip install 'pip<24.1'
python -m pip install -r requirements/research.txt
python -m pip install -e . --no-deps
python scripts/smoke_training_targets.py
```

The older pip constraint permits the legacy Lightning 1.5.10 package metadata.
For CUDA 12.1, the tested server used torch 2.5.1+cu121,
torch-scatter 2.1.2+pt25cu121 and torch-sparse 0.6.18+pt25cu121.
For CPU-only use, select CPU wheels instead; never mix extension builds from a
different torch/CUDA release. `requirements/tested-core.txt` records the core
versions observed on the server, not a complete cross-platform lockfile.

`validation/environment_report.json` records effective imported distribution
metadata, including module paths. The server has an existing overlay of package
directories; it was not rebuilt during this preparation. A clean environment
installation has not been validated, and this limitation must not be confused
with the two-graph CPU runtime smoke check.

For spectra/plots only, install `requirements/postprocess.txt` in a separate
environment and run `python scripts/test_continuation.py`.
`docs/environment.yml` builds the Sphinx documentation only.
