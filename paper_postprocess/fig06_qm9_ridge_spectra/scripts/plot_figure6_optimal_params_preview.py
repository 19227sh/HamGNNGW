#!/usr/bin/env python3
"""Regenerate Figure 6 with A2 in the original Frequency-conditioned slot."""

from __future__ import annotations

import csv
import json
import os
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls
from scipy.sparse import csc_matrix

import sys


ROOT = Path(__file__).resolve().parents[1]
A2_DATA = ROOT / "data" / "a2_frequency_matrices_20260929"
FIXED_DATA = ROOT / "data" / "fixed_frequency_matrices_20261009"
STATIC = ROOT / "data" / "static_structures"
REFERENCE = ROOT / "data" / "reference_frontier" / "figure6_causal_frontier_levels.csv"
OUT = ROOT / "output_optimal_params_preview"
if os.environ.get("FIG6_OUTPUT_DIR"):
    OUT = Path(os.environ["FIG6_OUTPUT_DIR"]).expanduser().resolve()
OUT.mkdir(exist_ok=True)
OUTPUT_STEM = OUT / "figure6_causal_frontier_errors"

SIDS = [15, 21, 52, 53, 61, 72, 75, 83, 87, 88, 92, 93, 100, 103, 104]
GIDS = [sid - 1 for sid in SIDS]
ADDED_SIDS = {53, 88, 100, 103, 104}
HA2EV = 27.21138602
POLE_STEP_EV = float(os.environ.get("FIG6_POLE_STEP_EV", "1.0"))
SMOOTHNESS_ALPHA = 1.0e-2
SELF_ENERGY_BROADENING_EV = 0.5
GREEN_FUNCTION_ETA_EV = 0.2
BASIS = {1: np.array([0, 1, 3, 4, 5]), 6: np.arange(14), 8: np.arange(14)}

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utilsaims as utils


def read_csc(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    header = struct.unpack_from("<16q", raw, 0)
    n_basis = int(header[3])
    nnz = int(header[5])
    offset = 128
    column_pointer = np.frombuffer(
        raw, dtype="<i8", count=n_basis, offset=offset
    ).astype(np.int64)
    offset += 8 * n_basis
    row_index = np.frombuffer(
        raw, dtype="<i4", count=nnz, offset=offset
    ).astype(np.int64)
    offset += 4 * nnz
    values = np.frombuffer(
        raw,
        dtype="<f8",
        count=2 * nnz if int(header[2]) else nnz,
        offset=offset,
    )
    if int(header[2]):
        values = values[0::2] + 1j * values[1::2]
    return csc_matrix(
        (values, row_index - 1, np.r_[column_pointer, nnz + 1] - 1),
        shape=(n_basis, n_basis),
    ).toarray()


def atom_ranges(basis_file: Path, n_atoms: int) -> dict[int, tuple[int, int]]:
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


def restore(
    graph: dict[str, np.ndarray], rows: np.ndarray, basis_file: Path
) -> np.ndarray:
    """Restore one padded atom-pair block array to a global orbital matrix."""

    z = np.asarray(graph["z"], dtype=int)
    edge_index = np.asarray(graph["edge_index"], dtype=int)
    cell_shift = np.asarray(graph["cell_shift"], dtype=int)
    ranges = atom_ranges(basis_file, len(z))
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


def fit_residues(omega_ev: np.ndarray):
    pole_count = int(round((800.0 - (-500.0)) / POLE_STEP_EV)) + 1
    poles = np.linspace(-500.0, 800.0, pole_count)
    kernel = 1.0 / (1j * omega_ev[:, None] - poles[None, :])
    second_difference = np.diff(np.eye(len(poles)), n=2, axis=0)
    matrix = np.vstack(
        [kernel.real, 0.5 * kernel.imag, np.sqrt(SMOOTHNESS_ALPHA) * second_difference]
    )

    def fit(values: np.ndarray) -> np.ndarray:
        rhs = np.r_[values.real, 0.5 * values.imag, np.zeros(len(second_difference))]
        return nnls(matrix, rhs, maxiter=10000)[0]

    def evaluate(residues: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (1.0 / (np.asarray(z, dtype=complex)[:, None] - poles[None, :])) @ residues

    return fit, evaluate


def solve_qp(
    fit,
    evaluate,
    omega_ev: np.ndarray,
    sigma_iw: np.ndarray,
    mu_ha: float,
    vxc: complex,
    eigenvalue: complex,
    exx: complex,
) -> tuple[float, bool]:
    residues = fit(sigma_iw * HA2EV)
    energy_ev = float(np.real(eigenvalue) * HA2EV)
    for _ in range(10000):
        # The report specifies a 0.5 eV retarded broadening: evaluate in the
        # upper half-plane, not at a real-energy offset of +0.5 eV.
        sigma_real = evaluate(
            residues,
            [energy_ev - mu_ha * HA2EV + 1j * SELF_ENERGY_BROADENING_EV],
        )[0].real
        residual = (eigenvalue - vxc + exx).real * HA2EV + sigma_real - energy_ev
        energy_ev += (0.1 if abs(residual) > 2.72e-4 else 0.01) * residual
        if abs(residual) < 2.72e-5:
            return energy_ev, True
    return energy_ev, False


def frontier_indices(log_file: Path, lower: int, upper: int) -> tuple[int, int]:
    rows: list[tuple[int, float]] = []
    active = False
    for line in log_file.read_text(errors="ignore").splitlines():
        if "GW quasi-particle energy levels" in line:
            active = True
            continue
        if not active:
            continue
        parts = line.split()
        if len(parts) >= 7 and parts[0].isdigit():
            state = int(parts[0]) - 1
            occupancy = float(parts[1])
            if lower <= state < upper:
                rows.append((state, occupancy))
        if rows and "Valence band maximum" in line:
            break
    first_unoccupied = next(index for index, item in enumerate(rows) if item[1] <= 1.0e-6)
    return rows[first_unoccupied - 1][0] - lower, rows[first_unoccupied][0] - lower


def main() -> int:
    with REFERENCE.open(encoding="utf-8") as handle:
        reference_rows = list(csv.DictReader(handle))
    reference_by_sid = {int(row["structure_id"]): row for row in reference_rows}
    rows: list[dict[str, float | int]] = []

    for sid, gid in zip(SIDS, GIDS):
        structure_dir = STATIC / f"structure_{gid}"
        layout = np.load(A2_DATA / f"layout_{gid}.npz")
        graph = {key: layout[key] for key in layout.files}
        prediction_real = np.load(
            A2_DATA / f"structure_{sid}_prediction_real_blocks.npy"
        )
        prediction_imag = np.load(
            A2_DATA / f"structure_{sid}_prediction_imag_blocks.npy"
        )
        target_real = np.load(A2_DATA / f"structure_{sid}_target_real_blocks.npy")
        target_imag = np.load(A2_DATA / f"structure_{sid}_target_imag_blocks.npy")
        fixed_prediction = None
        if sid in ADDED_SIDS:
            fixed_real = np.load(
                FIXED_DATA / f"structure_{sid}_prediction_real_blocks.npy"
            )
            fixed_imag = np.load(
                FIXED_DATA / f"structure_{sid}_prediction_imag_blocks.npy"
            )
            fixed_prediction = np.asarray(
                [
                    restore(
                        graph,
                        fixed_real[f] + 1j * fixed_imag[f],
                        structure_dir / "basis-indices.out",
                    )
                    for f in range(32)
                ]
            )
        prediction = np.asarray(
            [
                restore(
                    graph,
                    prediction_real[f] + 1j * prediction_imag[f],
                    structure_dir / "basis-indices.out",
                )
                for f in range(32)
            ]
        )
        target = np.asarray(
            [
                restore(
                    graph,
                    target_real[f] + 1j * target_imag[f],
                    structure_dir / "basis-indices.out",
                )
                for f in range(32)
            ]
        )

        lower, upper = utils.read_aims_state_limits(structure_dir / "job.log")
        mu = utils.get_chemical_potential(structure_dir / "job.log", unit="ha")
        omega_iw = utils.read_self_energy_binary(structure_dir / "self_energy_grid.dat") * HA2EV
        eigenvectors = read_csc(structure_dir / "matrix_data" / "C_spin_01_kpt_000001.csc")
        h_nao = read_csc(structure_dir / "matrix_data" / "H_spin_01_kpt_000001.csc")
        exact_x = read_csc(
            structure_dir / "matrix_data" / "exact_x_matr_spin_1_kpt_000001.csc"
        )
        vxc = read_csc(
            structure_dir / "matrix_data" / "xc_matr_spin_1_kpt_000001.csc"
        )
        h_ks = np.conjugate(eigenvectors.T) @ h_nao @ eigenvectors
        h_ks = h_ks[lower:upper, lower:upper]
        exact_x = exact_x[lower:upper, lower:upper]
        vxc = vxc[lower:upper, lower:upper]
        homo, lumo = frontier_indices(structure_dir / "job.log", lower, upper)
        fit, evaluate = fit_residues(omega_iw)

        qp: dict[str, dict[str, tuple[float, bool] | float]] = {}
        qp_inputs = [("target", target), ("frequency_conditioned", prediction)]
        if fixed_prediction is not None:
            qp_inputs.append(("fixed_frequency", fixed_prediction))
        for label, array in qp_inputs:
            sigma_ks = np.asarray(
                [np.conjugate(eigenvectors.T) @ matrix @ eigenvectors for matrix in array]
            )[:, lower:upper, lower:upper]
            qp[label] = {}
            for frontier_label, index in (("homo", homo), ("lumo", lumo)):
                qp[label][frontier_label] = solve_qp(
                    fit,
                    evaluate,
                    omega_iw,
                    sigma_ks[:, index, index],
                    mu,
                    vxc[index, index],
                    h_ks[index, index],
                    exact_x[index, index],
                )
            qp[label]["gap"] = qp[label]["lumo"][0] - qp[label]["homo"][0]

        reference = reference_by_sid.get(sid)
        row: dict[str, float | int] = {"structure_id": sid}
        for frontier_label in ("homo", "lumo", "gap"):
            a2_error = (
                abs(qp["frequency_conditioned"][frontier_label][0] - qp["target"][frontier_label][0])
                if frontier_label != "gap"
                else abs(qp["frequency_conditioned"][frontier_label] - qp["target"][frontier_label])
            )
            if sid in ADDED_SIDS:
                fixed_error = abs(
                    qp["fixed_frequency"][frontier_label][0] - qp["target"][frontier_label][0]
                    if frontier_label != "gap"
                    else qp["fixed_frequency"][frontier_label] - qp["target"][frontier_label]
                )
            else:
                fixed_error = float(reference[f"{frontier_label}_fixed_frequency_abs_error_ev"])
            row[f"{frontier_label}_frequency_conditioned_abs_error_ev"] = float(a2_error)
            row[f"{frontier_label}_fixed_frequency_abs_error_ev"] = fixed_error
        rows.append(row)
        print(sid, row, flush=True)

    methods = ("frequency_conditioned", "fixed_frequency")
    method_labels = {
        "frequency_conditioned": "Frequency-conditioned",
        "fixed_frequency": "Fixed-frequency",
    }
    # Keep the method order and all values unchanged, but use the swapped
    # visual mapping adopted for the updated article figures.
    colors = {"frequency_conditioned": "#f58518", "fixed_frequency": "#4c78a8"}
    metrics = ("homo", "lumo", "gap")
    means = {
        metric: {
            method: float(
                np.mean(
                    [row[f"{metric}_{method}_abs_error_ev"] for row in rows]
                )
            )
            for method in methods
        }
        for metric in metrics
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), dpi=300)
    x = np.arange(len(metrics))
    width = 0.34
    for index, method in enumerate(methods):
        offset = (index - 0.5) * width
        axes[0].bar(
            x + offset,
            [means[metric][method] for metric in metrics],
            width,
            color=colors[method],
            label=method_labels[method],
        )
        for metric_index, metric in enumerate(metrics):
            values = [
                row[f"{metric}_{method}_abs_error_ev"] for row in rows
            ]
            axes[1].scatter(
                np.full(len(values), x[metric_index] + offset),
                values,
                s=8,
                color=colors[method],
            )
    axes[0].set_xticks(x, ["HOMO", "LUMO", "GAP"])
    axes[0].set_ylabel("Mean absolute error (eV)")
    axes[0].legend(frameon=False, handlelength=2.2)
    axes[1].set_xticks(x, ["HOMO", "LUMO", "GAP"])
    axes[1].set_ylabel("Per-structure absolute error (eV)")
    figure.tight_layout(pad=0.5)
    figure.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300)
    figure.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    plt.close(figure)

    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "frequency_conditioned_source": "A2",
                "plotted_models": ["Frequency-conditioned", "Fixed-frequency"],
                "means": means,
                "structures": SIDS,
                "added_structures": sorted(ADDED_SIDS),
                "method_mapping": {
                    "A2": "Frequency-conditioned",
                    "without_w": "Fixed-frequency",
                },
                "continuation": {
                    "model": "Sigma(z) = sum_j R_j / (z - E_j), R_j >= 0",
                    "pole_support_eV": [-500.0, 800.0],
                    "pole_step_eV": POLE_STEP_EV,
                    "smoothness_alpha": SMOOTHNESS_ALPHA,
                    "real_weight": 1.0,
                    "imag_weight": 0.5,
                    "retarded_broadening_gamma_eV": SELF_ENERGY_BROADENING_EV,
                    "green_function_eta_eV": GREEN_FUNCTION_ETA_EV,
                    "green_function_eta_status": "not used in QP fixed-point energy solver; only needed for spectral-function evaluation",
                },
                "fixed_frequency_source_added": "new without_w prediction matrices",
                "fixed_frequency_source_original": "existing causal frontier reference table",
                "parameter_scope": {
                    "delta_E_eV": POLE_STEP_EV,
                    "smoothness_alpha": SMOOTHNESS_ALPHA,
                    "self_energy_broadening_gamma_eV": SELF_ENERGY_BROADENING_EV,
                    "green_function_eta_eV": GREEN_FUNCTION_ETA_EV,
                },
                "fixed_frequency_recomputed_structure_ids": sorted(ADDED_SIDS),
                "fixed_frequency_archived_structure_ids": sorted(set(SIDS) - ADDED_SIDS),
                "warning": "The archived Fixed-frequency values for the original ten structures were not recomputed because their raw self-energy matrices are not present locally.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    update_data_manifests()
    print(OUTPUT_STEM.with_suffix(".pdf"))
    return 0


def update_data_manifests() -> None:
    """Record the added matrices and static inputs without dropping provenance."""
    added_path = A2_DATA / "additional_manifest_20261008.json"
    added = json.loads(added_path.read_text(encoding="utf-8"))
    for data_dir in (A2_DATA, STATIC):
        manifest_path = data_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["structure_ids"] = SIDS
        manifest["graph_ids"] = GIDS
        for side in ("real", "imag"):
            result = manifest["results"][side]
            known = {int(item["structure_id"]) for item in result["structures"]}
            for item in added["results"][side]:
                sid = int(item["display_structure_id"])
                if sid in known:
                    continue
                gid = int(item["graph_id"])
                result["structures"].append(
                    {
                        "structure_id": sid,
                        "graph_id": gid,
                        "keys": [f"{gid}_freq_{freq}" for freq in range(32)],
                        "block_shape": item["block_shape"],
                        "padded_block_mae_Ha": item["padded_block_mae_Ha"],
                    }
                )
            result["structures"].sort(key=lambda item: int(item["graph_id"]))
            result["n_structures"] = len(result["structures"])
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    (FIXED_DATA / "manifest.json").write_text(
        json.dumps(
            {
                "method": "without_w",
                "figure_label": "Fixed-frequency",
                "graph_ids": sorted(gid for gid in GIDS if gid + 1 in ADDED_SIDS),
                "structure_ids": sorted(ADDED_SIDS),
                "frequency_count": 32,
                "source": "analysis_tmp/a2_fig6_compare/a2_fig6_additional_20261008/without_w_20261009",
                "layout_source": "A2 graph layouts; verified matching graph ordering",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
