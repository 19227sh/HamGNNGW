#!/usr/bin/env python3
"""Regenerate the final complex self-energy error figure."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURE_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = FIGURE_ROOT.parent
OUTPUT_ROOT = FIGURE_ROOT / "final"
N_FREQUENCIES = 32
N_MATRIX_BLOCKS = 9
N_MATRIX_ELEMENTS = 196
HA_TO_EV = 27.21138602
# Plot the matrix-element error in meV rather than eV.
HA_TO_MEV = HA_TO_EV * 1.0e3

sys.path.insert(0, str(SOURCE_ROOT / "common"))
from plot_style import apply_paper_style  # noqa: E402


def load_error(version: str) -> np.ndarray:
    version_root = FIGURE_ROOT / "data" / version
    target = np.load(version_root / "target_hamiltonian.npy")
    prediction = np.load(version_root / "prediction_hamiltonian.npy")
    if target.shape != prediction.shape:
        raise ValueError(f"Shape mismatch for {version}: {target.shape} != {prediction.shape}")
    if target.ndim != 2 or target.shape[1] != N_MATRIX_ELEMENTS:
        raise ValueError(f"Unexpected matrix shape for {version}: {target.shape}")
    rows_per_structure = N_FREQUENCIES * N_MATRIX_BLOCKS
    if target.shape[0] % rows_per_structure:
        raise ValueError(f"Cannot infer structure count from {target.shape}")
    n_structures = target.shape[0] // rows_per_structure
    return np.abs(prediction - target).reshape(
        n_structures,
        N_FREQUENCIES,
        N_MATRIX_BLOCKS,
        N_MATRIX_ELEMENTS,
    ) * HA_TO_MEV


def main() -> None:
    real_error = load_error("real_version_8")
    imag_error = load_error("imag_version_0")
    if real_error.shape != imag_error.shape:
        raise ValueError(f"Real/imaginary shape mismatch: {real_error.shape} != {imag_error.shape}")

    complex_error = np.hypot(real_error, imag_error)
    mean = complex_error.mean(axis=(0, 2, 3))
    element_mae = complex_error.mean(axis=(0, 2))
    spread = element_mae.std(axis=1)
    frequency = np.arange(1, N_FREQUENCIES + 1)

    apply_paper_style()
    plt.rcParams["savefig.bbox"] = None
    fig, axis = plt.subplots(figsize=(237.869 / 72.0, 180.694 / 72.0), dpi=300)
    color = "#009e73"
    axis.plot(frequency, mean, color=color, marker="o", markersize=2.3, label=r"Mean $|\Delta\Sigma_c|$", zorder=2)
    axis.fill_between(
        frequency,
        mean - spread,
        mean + spread,
        color=color,
        alpha=0.18,
        linewidth=0,
        label=r"$\pm$1 std",
        zorder=1,
    )
    axis.set_xlabel("Imaginary-frequency point index")
    axis.set_ylabel(r"Matrix-element $|\Delta\Sigma_c|$ (meV)")
    axis.set_xlim(1, N_FREQUENCIES)
    axis.set_ylim(float(np.min(mean - spread)) * 1.08, float(np.max(mean + spread)) * 1.08)
    axis.set_xticks([1, 8, 16, 24, 32])
    axis.grid(False)
    axis.legend(frameon=False, loc="upper right", handlelength=1.8)
    fig.subplots_adjust(left=0.212, right=0.965, bottom=0.166, top=0.984)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "fig02_h2o_frequency_error"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()

