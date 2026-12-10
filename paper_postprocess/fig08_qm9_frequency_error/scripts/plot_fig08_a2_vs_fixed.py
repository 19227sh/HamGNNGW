#!/usr/bin/env python3
"""Generate Figure 8 with A2 replacing the original frequency-conditioned model."""

from __future__ import annotations

import csv
import json
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = SCRIPT_ROOT.parent
DATA_ROOT = FIGURE_ROOT / "data"
FIXED_CSV = DATA_ROOT / "fixed_frequency_metrics.csv"
FIXED_FULL32_CSV = DATA_ROOT / "fixed_frequency_metrics_full32.csv"
A2_DATA = DATA_ROOT / "a2_frequency_matrices_20260929"
A2_BASIS = DATA_ROOT / "a2_static_basis"
FIXED_DATA = DATA_ROOT / "fixed_frequency_matrices_20261009"
OUTPUT_ROOT = FIGURE_ROOT / "final"
OUTPUT_STEM = OUTPUT_ROOT / "fig08_qm9_frequency_error"

HA2EV = 27.211386245988
SIDS = [15, 21, 52, 53, 61, 72, 75, 83, 87, 88, 92, 93, 100, 103, 104]
GIDS = [sid - 1 for sid in SIDS]
ORIGINAL_SIDS = [15, 21, 52, 61, 72, 75, 83, 87, 92, 93]
ADDED_SIDS = {53, 88, 100, 103, 104}
N_FREQ = 32
RETAINED = 29
BASIS = {1: np.array([0, 1, 3, 4, 5]), 6: np.arange(14), 8: np.arange(14)}
# A2 is plotted in the same visual slot as the old frequency-conditioned
# prediction so that the replacement remains directly comparable to the paper.
COLORS = {"A2": "#f58518", "fixed_frequency": "#4c78a8"}
LABELS = {"A2": "Frequency-conditioned", "fixed_frequency": "Fixed-frequency"}


def atom_ranges(basis_file: Path, n_atoms: int) -> dict[int, tuple[int, int]]:
    """Read the contiguous global orbital range assigned to each atom."""

    orbital_atoms: list[int] = []
    for line in basis_file.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 5 and not parts[0].startswith("fn."):
            orbital_atoms.append(int(parts[2]) - 1)
    return {
        atom: (
            min(index for index, value in enumerate(orbital_atoms) if value == atom),
            max(index for index, value in enumerate(orbital_atoms) if value == atom),
        )
        for atom in range(n_atoms)
    }


def restore(graph: dict[str, np.ndarray], rows: np.ndarray, ranges: dict[int, tuple[int, int]]) -> np.ndarray:
    """Restore one block prediction to the global orbital matrix."""

    z = np.asarray(graph["z"], dtype=int)
    edge_index = np.asarray(graph["edge_index"], dtype=int)
    cell_shift = np.asarray(graph["cell_shift"], dtype=int)
    n_basis = max(upper for _, upper in ranges.values()) + 1
    blocks = {"[0, 0, 0]": np.zeros((n_basis, n_basis), dtype=complex)}

    def local_basis(atom: int) -> np.ndarray:
        selected = BASIS[int(z[atom])]
        start, end = ranges[atom]
        return selected if len(selected) == end - start + 1 else np.arange(14)

    for atom, (start, end) in ranges.items():
        selected = local_basis(atom)
        raw = np.asarray(rows[atom]).reshape(14, 14)
        blocks["[0, 0, 0]"][
            np.ix_(np.arange(start, end + 1), np.arange(start, end + 1))
        ] = raw[np.ix_(selected, selected)]

    for edge, (source, target) in enumerate(edge_index.T):
        key = f"[{cell_shift[edge, 0]}, {cell_shift[edge, 1]}, {cell_shift[edge, 2]}]"
        blocks.setdefault(key, np.zeros((n_basis, n_basis), dtype=complex))
        source_basis = local_basis(int(source))
        target_basis = local_basis(int(target))
        source_start, source_end = ranges[int(source)]
        target_start, target_end = ranges[int(target)]
        raw = np.asarray(rows[len(z) + edge]).reshape(14, 14)
        blocks[key][
            np.ix_(
                np.arange(source_start, source_end + 1),
                np.arange(target_start, target_end + 1),
            )
        ] = raw[np.ix_(source_basis, target_basis)]
    return sum(blocks.values())


def load_fixed_rows(full32: bool = False) -> list[dict[str, str]]:
    source = FIXED_FULL32_CSV if full32 else FIXED_CSV
    with source.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not full32 and len(rows) == 32:
        rows = rows[:-3]
    expected = N_FREQ if full32 else RETAINED
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} frequency rows, found {len(rows)}")
    return rows


def calculate_a2() -> tuple[np.ndarray, np.ndarray]:
    """Calculate global A2 errors using the same aggregation as the source Figure 8."""

    absolute_error_sum = np.zeros(N_FREQ)
    element_count = np.zeros(N_FREQ, dtype=np.int64)
    difference_norm_squared = np.zeros(N_FREQ)
    target_norm_squared = np.zeros(N_FREQ)
    for sid, gid in zip(SIDS, GIDS):
        layout = np.load(A2_DATA / f"layout_{gid}.npz")
        graph = {key: layout[key] for key in layout.files}
        ranges = atom_ranges(A2_BASIS / f"structure_{gid}" / "basis-indices.out", len(graph["z"]))
        prediction_real = np.load(
            A2_DATA / f"structure_{sid}_prediction_real_blocks.npy", mmap_mode="r"
        )
        prediction_imag = np.load(
            A2_DATA / f"structure_{sid}_prediction_imag_blocks.npy", mmap_mode="r"
        )
        target_real = np.load(
            A2_DATA / f"structure_{sid}_target_real_blocks.npy", mmap_mode="r"
        )
        target_imag = np.load(
            A2_DATA / f"structure_{sid}_target_imag_blocks.npy", mmap_mode="r"
        )
        for frequency in range(N_FREQ):
            prediction = restore(
                graph, prediction_real[frequency] + 1j * prediction_imag[frequency], ranges
            )
            target = restore(
                graph, target_real[frequency] + 1j * target_imag[frequency], ranges
            )
            difference = prediction - target
            absolute_error_sum[frequency] += float(np.sum(np.abs(difference)))
            element_count[frequency] += difference.size
            difference_norm_squared[frequency] += float(np.vdot(difference, difference).real)
            target_norm_squared[frequency] += float(np.vdot(target, target).real)
    mae = absolute_error_sum / element_count * HA2EV
    relative = np.sqrt(difference_norm_squared / target_norm_squared)
    return mae, relative


def target_statistics(structure_ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target norm, element count, and matrix-size diagnostics by frequency."""

    target_norm_squared = np.zeros(N_FREQ)
    element_count = np.zeros(N_FREQ, dtype=np.int64)
    structure_count = np.zeros(N_FREQ, dtype=np.int64)
    for sid in structure_ids:
        gid = sid - 1
        layout = np.load(A2_DATA / f"layout_{gid}.npz")
        graph = {key: layout[key] for key in layout.files}
        basis_file = A2_BASIS / f"structure_{gid}" / "basis-indices.out"
        ranges = atom_ranges(basis_file, len(graph["z"]))
        target_real = np.load(
            A2_DATA / f"structure_{sid}_target_real_blocks.npy", mmap_mode="r"
        )
        target_imag = np.load(
            A2_DATA / f"structure_{sid}_target_imag_blocks.npy", mmap_mode="r"
        )
        for frequency in range(N_FREQ):
            target = restore(
                graph, target_real[frequency] + 1j * target_imag[frequency], ranges
            )
            target_norm_squared[frequency] += float(np.vdot(target, target).real)
            element_count[frequency] += target.size
            structure_count[frequency] += 1
    return target_norm_squared, element_count, structure_count


def calculate_added_fixed_contributions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate direct Fixed-frequency contributions for the five added structures."""

    absolute_error_sum = np.zeros(N_FREQ)
    difference_norm_squared = np.zeros(N_FREQ)
    target_norm_squared = np.zeros(N_FREQ)
    for sid in sorted(ADDED_SIDS):
        gid = sid - 1
        layout = np.load(A2_DATA / f"layout_{gid}.npz")
        graph = {key: layout[key] for key in layout.files}
        basis_file = A2_BASIS / f"structure_{gid}" / "basis-indices.out"
        ranges = atom_ranges(basis_file, len(graph["z"]))
        fixed_real = np.load(
            FIXED_DATA / f"structure_{sid}_prediction_real_blocks.npy", mmap_mode="r"
        )
        fixed_imag = np.load(
            FIXED_DATA / f"structure_{sid}_prediction_imag_blocks.npy", mmap_mode="r"
        )
        target_real = np.load(
            A2_DATA / f"structure_{sid}_target_real_blocks.npy", mmap_mode="r"
        )
        target_imag = np.load(
            A2_DATA / f"structure_{sid}_target_imag_blocks.npy", mmap_mode="r"
        )
        for frequency in range(N_FREQ):
            fixed = restore(
                graph, fixed_real[frequency] + 1j * fixed_imag[frequency], ranges
            )
            target = restore(
                graph, target_real[frequency] + 1j * target_imag[frequency], ranges
            )
            difference = fixed - target
            absolute_error_sum[frequency] += float(np.sum(np.abs(difference)))
            difference_norm_squared[frequency] += float(np.vdot(difference, difference).real)
            target_norm_squared[frequency] += float(np.vdot(target, target).real)
    return absolute_error_sum, difference_norm_squared, target_norm_squared


def calculate_fixed_15(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Combine the archived ten-structure Fixed metrics with five direct additions.

    The original Figure 8 stores global element-weighted sums rather than
    per-structure rows.  The archived aggregate is therefore reconstructed
    using the original structures' target norms and element counts, then the
    five newly extracted Fixed-frequency matrices are added to those sums.
    """

    original_target_norm, original_elements, _ = target_statistics(ORIGINAL_SIDS)
    _, all_elements, _ = target_statistics(SIDS)
    added_abs, added_diff_norm, added_target_norm = calculate_added_fixed_contributions()
    old_abs = np.asarray(
        [float(row["without_w_mae_ev"]) for row in rows], dtype=float
    ) / HA2EV * original_elements[: len(rows)]
    old_diff_norm = np.asarray(
        [float(row["without_w_relative_frobenius"]) for row in rows], dtype=float
    ) ** 2 * original_target_norm[: len(rows)]
    total_elements = all_elements[: len(rows)].astype(float)
    total_abs = old_abs + added_abs[: len(rows)]
    total_diff_norm = old_diff_norm + added_diff_norm[: len(rows)]
    total_target_norm = original_target_norm[: len(rows)] + added_target_norm[: len(rows)]
    # `total_abs/total_elements` is the global element MAE over all 15
    # structures.
    mae = total_abs / total_elements * HA2EV
    relative = np.sqrt(total_diff_norm / total_target_norm)
    return mae, relative


def style_axis(axis: plt.Axes, ylabel: str, show_legend: bool) -> None:
    axis.set_xscale("log")
    axis.set_xlabel(r"$\omega$ (eV)")
    axis.set_ylabel(ylabel)
    axis.grid(False)
    if show_legend:
        axis.legend(frameon=False, handlelength=2.4, borderaxespad=0.4)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot A2 (as Frequency-conditioned) versus Fixed-frequency error."
    )
    parser.add_argument(
        "--full32",
        action="store_true",
        help="use all 32 frequency indices (0-31) and write separate full32 outputs",
    )
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_fixed_rows(full32=args.full32)
    a2_mae, a2_relative = calculate_a2()
    omega_ev = np.asarray(
        [float(row.get("omega_ev", float(row["omega_ha"]) * HA2EV)) for row in rows]
    )
    fixed_mae, fixed_relative = calculate_fixed_15(rows)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    output_suffix = "_full32" if args.full32 else ""
    output_stem = OUTPUT_ROOT / f"fig08_qm9_frequency_error{output_suffix}"
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), dpi=300)
    for model, mae_values, relative_values, marker, linestyle in (
        ("A2", a2_mae[: len(rows)], a2_relative[: len(rows)], "s", "--"),
        ("fixed_frequency", fixed_mae, fixed_relative, "o", "-"),
    ):
        axes[0].plot(
            omega_ev,
            mae_values,
            color=COLORS[model],
            marker=marker,
            ms=2.2,
            lw=1.0,
            ls=linestyle,
            label=LABELS[model],
        )
        axes[1].plot(
            omega_ev,
            relative_values,
            color=COLORS[model],
            marker=marker,
            ms=2.2,
            lw=1.0,
            ls=linestyle,
            label=LABELS[model],
        )

    style_axis(axes[0], "Element MAE (eV)", show_legend=True)
    style_axis(axes[1], "Relative Frobenius error", show_legend=False)
    axes[0].text(0.96, 0.95, "(a)", transform=axes[0].transAxes, ha="right", va="top")
    axes[1].text(0.96, 0.95, "(b)", transform=axes[1].transAxes, ha="right", va="top")
    fig.tight_layout(pad=0.55, w_pad=1.0)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(output_stem.with_suffix(".png"), bbox_inches=None)
    plt.close(fig)

    output_rows = []
    for index, row in enumerate(rows):
        output_rows.append(
            {
                "frequency_index": row["frequency_index"],
                "omega_ha": row["omega_ha"],
                "omega_ev": float(omega_ev[index]),
                "frequency_conditioned_mae_ev": float(a2_mae[index]),
                "frequency_conditioned_relative_frobenius": float(a2_relative[index]),
                "fixed_frequency_mae_ev": float(fixed_mae[index]),
                "fixed_frequency_relative_frobenius": float(fixed_relative[index]),
            }
        )
    metrics_name = (
        "figure8_frequency_metrics_a2_vs_fixed_full32.csv"
        if args.full32
        else "figure8_frequency_metrics_a2_vs_fixed.csv"
    )
    metrics_path = OUTPUT_ROOT / metrics_name
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {
        "models": ["Frequency-conditioned", "Fixed-frequency"],
        "frequency_conditioned_source": "A2",
        "structures": SIDS,
        "structure_count": len(SIDS),
        "added_structures": sorted(ADDED_SIDS),
        "aggregation": "global element-weighted average over 15 structures",
        "frequency_count": len(rows),
        "frequency_indices": [int(row["frequency_index"]) for row in rows],
        "frequency_conditioned_mean_mae_ev": float(np.mean(a2_mae[: len(rows)])),
        "frequency_conditioned_mean_relative_frobenius": float(np.mean(a2_relative[: len(rows)])),
        "fixed_frequency_mean_mae_ev": float(np.mean(fixed_mae)),
        "fixed_frequency_mean_relative_frobenius": float(np.mean(fixed_relative)),
        "frequency_conditioned_max_mae_ev": float(np.max(a2_mae[: len(rows)])),
        "frequency_conditioned_max_relative_frobenius": float(np.max(a2_relative[: len(rows)])),
        "fixed_frequency_max_mae_ev": float(np.max(fixed_mae)),
        "fixed_frequency_max_relative_frobenius": float(np.max(fixed_relative)),
    }
    summary_name = (
        "figure8_frequency_metrics_a2_vs_fixed_full32_summary.json"
        if args.full32
        else "figure8_frequency_metrics_a2_vs_fixed_summary.json"
    )
    (OUTPUT_ROOT / summary_name).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(output_stem.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
