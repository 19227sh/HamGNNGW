#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rebuild_same_source_ac import (
    HA2EV,
    load_direct_sigc_ks,
    matrix_filename,
    old_thiele_spectrum,
    restore_matrix_from_blocks,
    ridge_spectrum,
    summarize_curve,
    write_dat,
)
from utilsaims import (
    get_chemical_potential,
    get_ks_matrix,
    read_aims_state_limits,
    read_elsi_to_csc_multiple_fn,
    read_self_energy_binary,
)

WORK = Path(__file__).resolve().parents[2] / "data" / "n4_structure0"
RESULTS = WORK / "results_lambda_1e-8"
GRAPH_REAL = WORK / "graphs" / "graph_data_se_w_real.npz"
STRUCTURE_DIR = WORK / "static"
N_FREQUENCIES = 32
NAC = 16
RIDGE_LAMBDA = 1.0e-8
DEN_WEIGHT = 10.0
DEN_FLOOR = 1.0e-12
SHIFT_HA = 0.05
RES_EV = 0.01


def graph_rows(graph) -> int:
    return int(len(graph.z) + np.asarray(graph.edge_index).shape[1])


def graph_key(freq: int) -> str:
    return f"0_freq_{freq}"


def array_error(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = np.abs(prediction - target)
    return {"mae": float(np.mean(diff)), "max_abs": float(np.max(diff))}


def spectrum_error(omega_ev: np.ndarray, prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    absolute = np.abs(prediction - target)
    target_area = float(np.trapz(np.abs(target), omega_ev))
    return {
        "mae": float(np.mean(absolute)),
        "max_abs": float(np.max(absolute)),
        "relative_l1": float(np.trapz(absolute, omega_ev) / max(target_area, 1.0e-30)),
        "peak_shift_ev": float(omega_ev[int(np.argmax(prediction))] - omega_ev[int(np.argmax(target))]),
    }


def load_reference_matrices_compatible(structure_dir: Path, ispin: int = 0, ikpt: int = 0):
    aims_output = structure_dir / "aims.out"
    if not aims_output.exists():
        aims_output = structure_dir / "job.log"
    if not aims_output.exists():
        raise FileNotFoundError(f"No aims.out or job.log in {structure_dir}")
    ispin_1 = ispin + 1
    ikpt_1 = ikpt + 1
    names = [
        matrix_filename("C", ispin_1, ikpt_1),
        matrix_filename("S", ispin_1, ikpt_1),
        matrix_filename("H", ispin_1, ikpt_1),
        matrix_filename("exx", ispin_1, ikpt_1),
        matrix_filename("xc", ispin_1, ikpt_1),
    ]
    matrices = read_elsi_to_csc_multiple_fn(
        *names,
        fn_targz=str(structure_dir / "matrix_data"),
        verbose=False,
        concurrent=False,
    )
    if any(matrix is None for matrix in matrices):
        missing = [name for name, matrix in zip(names, matrices) if matrix is None]
        raise FileNotFoundError(f"Missing matrices in {structure_dir}/matrix_data.tar.gz: {missing}")
    eigenvec, overlap, h_nao, exx_ks, vxc_ks = matrices
    lower, upper = read_aims_state_limits(str(aims_output))
    chemical_potential = get_chemical_potential(str(aims_output), unit="Ha")
    h_ks = np.conjugate(eigenvec.T) @ h_nao @ eigenvec
    h_ks = h_ks[lower:upper, lower:upper]
    return lower, upper, chemical_potential, eigenvec, overlap, h_ks, exx_ks, vxc_ks


def rebuild_sigma_nao(graphs: list, blocks: np.ndarray, structure_dir: Path) -> np.ndarray:
    matrices = []
    offset = 0
    for graph in graphs:
        row_count = graph_rows(graph)
        matrices.append(restore_matrix_from_blocks(graph, blocks[offset:offset + row_count], structure_dir))
        offset += row_count
    if offset != blocks.shape[0]:
        raise ValueError(f"Consumed {offset} rows, but block array has {blocks.shape[0]}")
    return np.asarray(matrices, dtype=np.complex128)


def plot_n4(output_dir: Path, omega_ev: np.ndarray, mu_ev: float, curves: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=170, sharex=True)
    for ax, (title, target, pred) in zip(
        axes,
        [
            ("Thiele", curves["thiele_target"], curves["thiele_prediction"]),
            (f"Ridge (lambda={RIDGE_LAMBDA:g})", curves["ridge_target"], curves["ridge_prediction"]),
        ],
    ):
        ax.plot(omega_ev, target, color="tab:blue", linewidth=1.8, label="target")
        ax.plot(omega_ev, pred, color="tab:orange", linewidth=1.8, label="prediction")
        ax.axvline(mu_ev, color="black", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Energy [eV]")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Spectral function [Ha^-1]")
    fig.suptitle("(H2O)4 structure_0 spectral function: target vs prediction")
    fig.tight_layout()
    fig.savefig(output_dir / "n4_structure0_spectrum_target_vs_prediction.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 5.5), dpi=170)
    rel_ev = omega_ev - mu_ev
    ax.plot(rel_ev, curves["ridge_target"], color="tab:blue", linewidth=2.0, label="target")
    ax.plot(rel_ev, curves["ridge_prediction"], color="tab:orange", linewidth=2.0, label="prediction")
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Energy - chemical potential [eV]")
    ax.set_ylabel("Spectral function [Ha^-1]")
    ax.set_title(f"(H2O)4 structure_0, ridge AC lambda={RIDGE_LAMBDA:g}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "n4_structure0_ridge_target_vs_prediction.png")
    plt.close(fig)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    graph_dict = np.load(GRAPH_REAL, allow_pickle=True)["graph"].item()
    graphs = [graph_dict[graph_key(freq)] for freq in range(N_FREQUENCIES)]
    rows_total = sum(graph_rows(g) for g in graphs)

    real_target = np.load(WORK / "real" / "version_0" / "target_hamiltonian.npy")
    real_prediction = np.load(WORK / "real" / "version_0" / "prediction_hamiltonian.npy")
    imag_target = np.load(WORK / "imag" / "version_0" / "target_hamiltonian.npy")
    imag_prediction = np.load(WORK / "imag" / "version_0" / "prediction_hamiltonian.npy")
    for name, arr in [("real_target", real_target), ("real_prediction", real_prediction), ("imag_target", imag_target), ("imag_prediction", imag_prediction)]:
        if arr.shape != (rows_total, 196):
            raise ValueError(f"{name} shape {arr.shape} != {(rows_total, 196)}")

    target_blocks = real_target.astype(np.float64) + 1.0j * imag_target.astype(np.float64)
    prediction_blocks = real_prediction.astype(np.float64) + 1.0j * imag_prediction.astype(np.float64)
    np.save(RESULTS / "target_hamiltonian.npy", target_blocks)
    np.save(RESULTS / "prediction_hamiltonian.npy", prediction_blocks)

    target_nao = rebuild_sigma_nao(graphs, target_blocks, STRUCTURE_DIR)
    prediction_nao = rebuild_sigma_nao(graphs, prediction_blocks, STRUCTURE_DIR)
    np.save(RESULTS / "self_energy_nao_target.npy", target_nao)
    np.save(RESULTS / "self_energy_nao_prediction.npy", prediction_nao)

    lower, upper, mu, eigenvec, overlap, h_ks, exx_ks, vxc_ks = load_reference_matrices_compatible(STRUCTURE_DIR)
    target_ks = np.asarray([get_ks_matrix(eigenvec, matrix) for matrix in target_nao])
    prediction_ks = np.asarray([get_ks_matrix(eigenvec, matrix) for matrix in prediction_nao])
    np.save(RESULTS / "self_energy_ks_target.npy", target_ks)
    np.save(RESULTS / "self_energy_ks_prediction.npy", prediction_ks)

    omega_imag = read_self_energy_binary(str(STRUCTURE_DIR / "self_energy_grid.dat"))
    np.save(RESULTS / "omega_imag.npy", omega_imag)
    direct_ks = load_direct_sigc_ks(STRUCTURE_DIR, omega_imag, 0, 0)
    direct_errors = {}
    if direct_ks.size:
        direct_errors = {
            "target_vs_direct": array_error(target_ks, direct_ks),
            "prediction_vs_direct": array_error(prediction_ks, direct_ks),
        }

    omega_real = np.arange(mu - 20.0 / HA2EV, mu + 20.0 / HA2EV, RES_EV / HA2EV)
    omega_ev = omega_real * HA2EV
    thiele_target, thiele_target_qp = old_thiele_spectrum(omega_real, omega_imag, target_ks, h_ks, vxc_ks, exx_ks, mu, NAC, SHIFT_HA)
    thiele_prediction, thiele_prediction_qp = old_thiele_spectrum(omega_real, omega_imag, prediction_ks, h_ks, vxc_ks, exx_ks, mu, NAC, SHIFT_HA)
    ridge_target, ridge_target_qp = ridge_spectrum(omega_real, omega_imag, target_ks, h_ks, vxc_ks, exx_ks, mu, NAC, RIDGE_LAMBDA, DEN_WEIGHT, DEN_FLOOR, SHIFT_HA)
    ridge_prediction, ridge_prediction_qp = ridge_spectrum(omega_real, omega_imag, prediction_ks, h_ks, vxc_ks, exx_ks, mu, NAC, RIDGE_LAMBDA, DEN_WEIGHT, DEN_FLOOR, SHIFT_HA)

    curves = {
        "thiele_target": thiele_target,
        "thiele_prediction": thiele_prediction,
        "ridge_target": ridge_target,
        "ridge_prediction": ridge_prediction,
    }
    for name, arr in curves.items():
        write_dat(RESULTS / f"{name}.dat", omega_ev, arr)
    plot_n4(RESULTS, omega_ev, mu * HA2EV, curves)

    summary = {
        "sample": {"label": "n4", "molecules": 4, "source_structure_id": 0, "source_dir": str(STRUCTURE_DIR)},
        "model": {
            "real_checkpoint": "/home/shenwd/HamGNN/test_H2O_mix/real_w_split/version_0/checkpoints/epoch=199-val_loss=0.000000.ckpt",
            "imag_checkpoint": "/home/shenwd/HamGNN/test_H2O_mix/imag_w_split/version_0/checkpoints/epoch=195-val_loss=0.000000.ckpt",
            "training_split": "split_by_structure_balanced_seed20260617_84_10_11.npz",
        },
        "analytic_continuation": {
            "nac": NAC,
            "ridge_lambda": RIDGE_LAMBDA,
            "denominator_weight": DEN_WEIGHT,
            "denominator_floor": DEN_FLOOR,
            "shift_ha": SHIFT_HA,
            "resolution_ev": RES_EV,
        },
        "graph": {"n_atoms": int(len(graphs[0].z)), "n_edges": int(np.asarray(graphs[0].edge_index).shape[1]), "rows_per_frequency": graph_rows(graphs[0]), "n_frequencies": len(graphs), "total_rows": rows_total},
        "block_errors": {
            "real_prediction_vs_target": array_error(real_prediction, real_target),
            "imag_prediction_vs_target": array_error(imag_prediction, imag_target),
            "complex_prediction_vs_target": array_error(prediction_blocks, target_blocks),
        },
        "ks_errors": {"prediction_vs_target": array_error(prediction_ks, target_ks), **direct_errors},
        "spectra": {
            "thiele_target": summarize_curve(omega_ev, thiele_target),
            "thiele_prediction": summarize_curve(omega_ev, thiele_prediction),
            "thiele_error": spectrum_error(omega_ev, thiele_prediction, thiele_target),
            "ridge_target": summarize_curve(omega_ev, ridge_target),
            "ridge_prediction": summarize_curve(omega_ev, ridge_prediction),
            "ridge_error": spectrum_error(omega_ev, ridge_prediction, ridge_target),
        },
        "qp": {
            "thiele_target": thiele_target_qp,
            "thiele_prediction": thiele_prediction_qp,
            "ridge_target": ridge_target_qp,
            "ridge_prediction": ridge_prediction_qp,
        },
        "files": {
            "spectrum_png": str(RESULTS / "n4_structure0_spectrum_target_vs_prediction.png"),
            "ridge_png": str(RESULTS / "n4_structure0_ridge_target_vs_prediction.png"),
            "summary": str(RESULTS / "summary.json"),
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"block_errors": summary["block_errors"], "ks_errors": summary["ks_errors"], "spectra": summary["spectra"], "files": summary["files"]}, indent=2), flush=True)
    print(f"Wrote {RESULTS / 'summary.json'}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
