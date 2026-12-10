# Completed uniform fixed-frequency recomputation

Completed on 2026-12-07 using the original 640 without_w predictions.
See REPORT_CN.md, summary.json, validation.json, and metrics.csv for results.

Run `python recompute_uniform15.py` to reproduce the computation using the recovered inputs.
20 fixed frontier fits were newly solved and 70 identical fits reused; all 90 fits were independently verified against the shared objective.
The local with_w continuation parameters were retained exactly.
