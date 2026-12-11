# Paper graph data (separate download)

This directory is reserved for the HamGNNGW paper datasets. It is separate
from upstream HamGNN examples and from the preparation scripts in `../H2O_w/`.
The large data files are intentionally absent from Git history.

Download every numbered volume and the metadata assets from the
[graph-data-v1 release](https://github.com/19227sh/HamGNNGW/releases/tag/graph-data-v1).
From the repository root, run:

```bash
python scripts/extract_paper_graphs.py --parts /path/to/downloaded-assets
```

The resulting directories are `test_C60_w/ml_dataset_v1/`, `test_QM9_640/`,
and `test_H2O_mix_w/mixed_train/data/`. Full descriptions, compatibility notes
and split provenance are in [docs/DATASETS.md](../../docs/DATASETS.md).
