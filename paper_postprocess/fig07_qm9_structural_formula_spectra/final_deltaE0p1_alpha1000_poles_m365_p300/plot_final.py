"""Export selected alpha=1000 spectra using the unchanged original plotting block."""
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCE = ROOT / "scripts" / "plot_figure7_causal_with_a2.py"
DATA = ROOT / "alpha_scan_d0p1_poles_m365_p300" / "results" / "alpha1000_spectra.npz"
OUTPUT_STEM = OUT / "figure7_causal_nonnegative_spectral_fit"

tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
start = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "plt.rcParams.update")
end = next(i for i in range(start, len(main.body)) if isinstance(main.body[i], ast.Expr) and isinstance(main.body[i].value, ast.Call) and ast.unparse(main.body[i].value.func) == "plt.close")
title_node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PANEL_TITLES" for t in n.targets))
titles = ast.literal_eval(title_node.value)

with np.load(DATA) as data:
    energy = data["energy_ev"].copy()
    poles = data["poles_ev"]
    assert len(poles) == 6651 and np.allclose(poles[[0, -1]], [-365, 300])
    assert np.allclose(np.diff(poles), 0.1)
    curves = {sid: (energy, {label: data[f"structure_{sid}_{label}"].copy() for label in ("target", "frequency_conditioned", "fixed_frequency")}) for sid in range(1, 5)}
    assert all(np.all(np.isfinite(v)) and np.min(v) >= -1e-10 for _, spectra in curves.values() for v in spectra.values())

plt.rcdefaults()
namespace = dict(plt=plt, curves=curves, PANEL_TITLES=titles, SIDS=range(1, 5), OUTPUT_STEM=OUTPUT_STEM)
block = ast.Module(body=main.body[start:end + 1], type_ignores=[])
exec(compile(ast.fix_missing_locations(block), str(SOURCE), "exec"), namespace)
fig, axes = namespace["fig"], namespace["axes"]
report = {
    "parameters": {"delta_E_eV": 0.1, "support_eV": [-365, 300], "alpha": 1000, "gamma_eV": 0.5, "eta_eV": 0.2},
    "data": str(DATA),
    "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    "format_source": str(SOURCE),
    "format_source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "plotting_block": "Unchanged AST extracted from original main(), from rcParams.update through plt.close",
    "matplotlib_version": matplotlib.__version__,
    "figsize_inches": fig.get_size_inches().tolist(),
    "axes_bounds": [ax.get_position().bounds for ax in axes.flat],
    "font_family": list(plt.rcParams["font.family"]),
    "label_fontsize": axes[1, 0].xaxis.label.get_fontsize(),
    "tick_fontsize": axes[1, 0].get_xticklabels()[0].get_fontsize(),
    "legend_fontsize": fig.legends[0].get_texts()[0].get_fontsize(),
    "panel_title_fontsize": axes[0, 0].texts[0].get_fontsize(),
    "pdf_fonttype": plt.rcParams["pdf.fonttype"],
}
(OUT / "parameters_and_format.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print(OUTPUT_STEM.with_suffix(".pdf"))
