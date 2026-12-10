#!/usr/bin/env python3
"""Generate Figure 9 with A2 replacing the original frequency-conditioned panel."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = SCRIPT_ROOT.parent
DATA_ROOT = FIGURE_ROOT / "data"
SOURCE_NPZ = DATA_ROOT / "figure8_low_error_sid15_freq28_a2_source.npz"
REFERENCE_NPZ = DATA_ROOT / "figure8_low_error_sid15_freq28_reference.npz"
SUMMARY_PATH = DATA_ROOT / "summary.json"
OUTPUT_ROOT = FIGURE_ROOT / "final"
OUTPUT_STEM = OUTPUT_ROOT / "fig09_qm9_error_heatmap"

REFERENCE_VMIN_EV = 7.070052590037683e-05
REFERENCE_VMAX_EV = 0.2533250798738456
PANEL_LABEL_SIZE = 8.5


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    with np.load(SOURCE_NPZ) as data:
        errors = {
            "frequency_conditioned": np.asarray(data["A2_error_ev"]),
            "fixed_frequency": np.asarray(data["without_w_error_ev"]),
        }
        target = np.asarray(data["target"])
        a2_prediction = np.asarray(data["A2_prediction"])
        omega_ha = float(data["omega_ha"])
    with np.load(REFERENCE_NPZ) as reference:
        reference_target = np.asarray(reference["target"])
    target_alignment_error = float(np.max(np.abs(target - reference_target)))
    if target_alignment_error > 1.0e-12:
        raise ValueError(f"Target mismatch between source arrays: {target_alignment_error}")

    vmax = max(REFERENCE_VMAX_EV, *(float(np.max(values)) for values in errors.values()))
    norm = LogNorm(vmin=REFERENCE_VMIN_EV, vmax=vmax)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    model_order = ("frequency_conditioned", "fixed_frequency")
    model_labels = {
        "frequency_conditioned": "Frequency-conditioned",
        "fixed_frequency": "Fixed-frequency",
    }
    fig = plt.figure(figsize=(7.2, 2.85), dpi=300, layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), wspace=0.08)
    axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]))
    colorbar_axis = fig.add_subplot(grid[0, 2])

    image = None
    for axis, model, panel_label in zip(axes, model_order, ("(a)", "(b)")):
        image = axis.imshow(
            np.maximum(errors[model], REFERENCE_VMIN_EV),
            origin="lower",
            cmap="viridis",
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_xlabel(r"Orbital index $j$")
        axis.set_ylabel(r"Orbital index $i$")
        axis.set_title(model_labels[model])
        axis.text(
            0.025,
            0.975,
            panel_label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=PANEL_LABEL_SIZE,
            color="white",
            fontweight="bold",
        )

    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label(r"$|\Delta\Sigma_{c,ij}|$ (eV)")
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)

    derived_npz = DATA_ROOT / "figure8_low_error_sid15_freq28_a2_vs_fixed.npz"
    np.savez_compressed(
        derived_npz,
        frequency_conditioned_error_ev=errors["frequency_conditioned"],
        fixed_frequency_error_ev=errors["fixed_frequency"],
        target=target,
        A2_prediction=a2_prediction,
        omega_ha=omega_ha,
        omega_ev=float(summary["selected"]["omega_ev"]),
    )
    output_summary = {
        "models": ["Frequency-conditioned", "Fixed-frequency"],
        "frequency_conditioned_source": "A2",
        "structure_id": int(summary.get("structure_id", 15)),
        "frequency_index": int(summary["selected"]["frequency_index"]),
        "omega_ev": float(summary["selected"]["omega_ev"]),
        "target_alignment_max_abs": target_alignment_error,
        "mae_ev": {model: float(np.mean(errors[model])) for model in model_order},
        "max_error_ev": {model: float(np.max(errors[model])) for model in model_order},
    }
    (OUTPUT_ROOT / "fig09_qm9_error_heatmap_a2_vs_fixed_summary.json").write_text(
        json.dumps(output_summary, indent=2), encoding="utf-8"
    )
    print(OUTPUT_STEM.with_suffix(".pdf"))
    print(f"selected omega = {output_summary['omega_ev']:.2f} eV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
