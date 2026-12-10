#!/usr/bin/env python3
"""Preview spectra with shared axes and touching structural panels.

The script uses the archived self-energy matrices and FHI-aims static
matrices. It writes new preview curves only; manuscript figures are not
modified.
"""
from __future__ import annotations

import json
import re
import struct
import sys
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HA2EV = 27.21138602
CUTOFF_EV = 20.0
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 35.0
N_PARAMS = 16
SHIFT_HA = 0.05
RES_EV = 0.01
TARGET_LINEWIDTH = 1.5
PREDICTION_LINEWIDTH = 0.9

FIGURE_ROOT = Path(__file__).resolve().parents[2]
FIG4_ROOT = FIGURE_ROOT / "fig04_h2o_dimer_spectrum"
FIG4_DATA = FIG4_ROOT / "data" / "remote_640_test_H2O_n2_w_test"
FIG7_ROOT = FIGURE_ROOT / "fig07_qm9_structural_formula_spectra"
FIG7_DATA = FIG7_ROOT / "data" / "reference_ac_compare4"
OUT = FIGURE_ROOT / "state_cutoff_20eV_shared_axes_no_gap_labels_preview"


def make_frequency_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return an absolute-energy grid whose endpoints coincide with the axes."""
    n_points = int(round((DISPLAY_MAX_EV - DISPLAY_MIN_EV) / RES_EV)) + 1
    energy_ev = np.linspace(DISPLAY_MIN_EV, DISPLAY_MAX_EV, n_points)
    return energy_ev / HA2EV, energy_ev


def portable_elsi_bytes_to_dense(data: bytes) -> np.ndarray:
    """Read the Linux ELSI CSC binary format on Windows."""
    header = struct.unpack("<16q", data[:128])
    n_basis = int(header[3])
    nnz = int(header[5])
    matrix_type = int(header[2])

    col_offset = 128
    col_ptr = np.frombuffer(
        data, dtype="<i8", count=n_basis, offset=col_offset
    ).astype(np.int64)
    row_offset = col_offset + 8 * n_basis
    row_idx = np.frombuffer(
        data, dtype="<i4", count=nnz, offset=row_offset
    ).astype(np.int64)
    value_offset = row_offset + 4 * nnz
    if matrix_type == 0:
        values = np.frombuffer(
            data, dtype="<f8", count=nnz, offset=value_offset
        )
    else:
        raw = np.frombuffer(
            data, dtype="<f8", count=2 * nnz, offset=value_offset
        )
        values = raw[0::2] + 1j * raw[1::2]

    # ELSI stores the column starts as 1-based indices and appends nnz+1 as
    # the terminal pointer. Convert both conventions after appending it.
    col_ptr = np.r_[col_ptr, nnz + 1] - 1
    row_idx -= 1
    matrix = np.zeros((n_basis, n_basis), dtype=np.result_type(values, np.complex128))
    for col in range(n_basis):
        start, end = int(col_ptr[col]), int(col_ptr[col + 1])
        matrix[row_idx[start:end], col] = values[start:end]
    return matrix


def read_elsi_from_archive(archive: Path, filename: str) -> np.ndarray:
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.extractfile(f"matrix_data/{filename}")
        if member is None:
            raise FileNotFoundError(f"{filename} not found in {archive}")
        return portable_elsi_bytes_to_dense(member.read())


def read_state_limits(aims_out: Path) -> tuple[int, int]:
    pattern = re.compile(
        r"Actual lower/upper states to compute self-energy:\s*(\d+)\s+(\d+)"
    )
    for line in aims_out.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            return int(match.group(1)) - 1, int(match.group(2))
    raise ValueError(f"State limits not found in {aims_out}")


def read_chemical_potential_ev(aims_out: Path) -> float:
    pattern = re.compile(
        r"Chemical\s+potential(?:\s*\(Fermi level\))?.*?"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s*eV",
        re.IGNORECASE,
    )
    values = []
    for line in aims_out.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            values.append(float(match.group(1)))
    if not values:
        raise ValueError(f"Chemical potential not found in {aims_out}")
    return values[-1]


def read_self_energy_grid(path: Path) -> np.ndarray:
    data = path.read_bytes()
    nspin, nkpts, nstates, nfreq = struct.unpack("<4i", data[:16])
    del nspin, nkpts, nstates
    return np.frombuffer(data, dtype="<f8", count=nfreq, offset=16).copy()


def load_static_matrices(structure_dir: Path) -> tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray]:
    archive = structure_dir / "matrix_data.tar.gz"
    names = {
        "C": "C_spin_01_kpt_000001.csc",
        "H": "H_spin_01_kpt_000001.csc",
        "exx": "exact_x_matr_spin_1_kpt_000001.csc",
        "xc": "xc_matr_spin_1_kpt_000001.csc",
    }
    eigenvec = read_elsi_from_archive(archive, names["C"])
    h_nao = read_elsi_from_archive(archive, names["H"])
    exx_full = read_elsi_from_archive(archive, names["exx"])
    vxc_full = read_elsi_from_archive(archive, names["xc"])
    h_full = np.conjugate(eigenvec.T) @ h_nao @ eigenvec
    lb, ub = read_state_limits(structure_dir / "aims.out")
    mu_ev = read_chemical_potential_ev(structure_dir / "aims.out")
    return (
        lb,
        ub,
        mu_ev / HA2EV,
        h_full[lb:ub, lb:ub],
        vxc_full[lb:ub, lb:ub],
        exx_full[lb:ub, lb:ub],
    )


def ridge_fit(omega_imag: np.ndarray, sigma_iw: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    xs = 1j * np.asarray(omega_imag, dtype=np.float64)
    ys = np.asarray(sigma_iw, dtype=np.complex128)
    n_unknowns = min(N_PARAMS, len(xs))
    n_num = (n_unknowns + 1) // 2
    n_den = n_unknowns - n_num
    x_scale = max(float(np.max(np.abs(xs))), 1.0e-30)
    y_scale = max(float(np.max(np.abs(ys))), 1.0e-30)
    us = xs / x_scale
    rhs = ys / y_scale
    rows = np.zeros((len(xs), n_unknowns), dtype=np.complex128)
    for row, (u, y) in enumerate(zip(us, rhs)):
        rows[row, :n_num] = [u**power for power in range(n_num)]
        rows[row, n_num:] = [-y * u**power for power in range(1, n_den + 1)]
    normal = rows.conj().T @ rows
    vector = rows.conj().T @ rhs
    for power in range(1, n_num):
        normal[power, power] += lam * power * power
    for index in range(n_den):
        power = index + 1
        normal[n_num + index, n_num + index] += lam * 10.0 * power * power
    try:
        theta = np.linalg.solve(normal, vector)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(rows, rhs, rcond=None)
    denominator = np.r_[1.0 + 0j, theta[n_num:]]
    return theta[:n_num], denominator, x_scale, y_scale


def rational_eval(fit: tuple[np.ndarray, np.ndarray, float, float], z: np.ndarray) -> np.ndarray:
    numerator, denominator, x_scale, y_scale = fit
    u = np.asarray(z, dtype=np.complex128) / x_scale
    denominator_values = np.asarray(
        np.polynomial.polynomial.polyval(u, denominator), dtype=np.complex128
    )
    small = np.abs(denominator_values) < 1.0e-12
    if np.any(small):
        nonzero = np.abs(denominator_values[small]) >= np.finfo(float).tiny
        small_indices = np.where(small)[0]
        nonzero_indices = small_indices[nonzero]
        zero_indices = small_indices[~nonzero]
        denominator_values[nonzero_indices] *= (
            1.0e-12 / np.abs(denominator_values[nonzero_indices])
        )
        denominator_values[zero_indices] = 1.0e-12 + 0.0j
    numerator_values = np.polynomial.polynomial.polyval(u, numerator)
    return y_scale * numerator_values / denominator_values


def stable_svd_fit(omega_imag: np.ndarray, sigma_iw: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    xs = 1j * np.asarray(omega_imag, dtype=np.float64)
    ys = np.asarray(sigma_iw, dtype=np.complex128)
    n_unknowns = min(N_PARAMS, len(xs))
    n_num = (n_unknowns + 1) // 2
    n_den = n_unknowns - n_num
    x_scale = max(float(np.max(np.abs(xs))), 1.0e-30)
    y_scale = max(float(np.max(np.abs(ys))), 1.0e-30)
    us = xs / x_scale
    rhs = ys / y_scale
    design = np.zeros((len(xs), n_unknowns), dtype=np.complex128)
    for row, (u, y) in enumerate(zip(us, rhs)):
        design[row, :n_num] = [u**power for power in range(n_num)]
        design[row, n_num:] = [-y * u**power for power in range(1, n_den + 1)]
    theta, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    denominator = np.r_[1.0 + 0j, theta[n_num:]]
    return theta[:n_num], denominator, x_scale, y_scale


def state_mask(h_ks: np.ndarray, mu_ha: float) -> tuple[np.ndarray, np.ndarray]:
    state_energy_ev = np.real(np.diag(h_ks)) * HA2EV
    relative_energy_ev = state_energy_ev - mu_ha * HA2EV
    keep = relative_energy_ev <= CUTOFF_EV + 1.0e-9
    return keep, relative_energy_ev


def compute_h2o_spectrum(
    omega_real: np.ndarray,
    omega_imag: np.ndarray,
    sigma_ks: np.ndarray,
    h_ks: np.ndarray,
    vxc_ks: np.ndarray,
    exx_ks: np.ndarray,
    mu_ha: float,
    keep: np.ndarray,
) -> np.ndarray:
    z_real = omega_real - mu_ha
    per_state = np.zeros((len(omega_real), h_ks.shape[0]), dtype=np.float64)
    for state in range(h_ks.shape[0]):
        fit = ridge_fit(omega_imag, sigma_ks[:, state, state], lam=1.0e-10)
        sigma_real = rational_eval(fit, z_real)
        green_inv = (
            omega_real
            + vxc_ks[state, state]
            + 1j * SHIFT_HA
            - sigma_real
            - h_ks[state, state]
            - exx_ks[state, state]
        )
        per_state[:, state] = -np.imag(1.0 / green_inv) / (np.pi * HA2EV)
    return np.sum(per_state[:, keep], axis=1)


def compute_qm9_spectrum(
    omega_real: np.ndarray,
    omega_imag: np.ndarray,
    sigma_nao: np.ndarray,
    eigenvec: np.ndarray,
    h_ks: np.ndarray,
    vxc_ks: np.ndarray,
    exx_ks: np.ndarray,
    mu_ha: float,
    keep: np.ndarray,
) -> np.ndarray:
    sigma_ks = np.asarray(
        [np.conjugate(eigenvec.T) @ matrix @ eigenvec for matrix in sigma_nao]
    )
    z_real = omega_real - mu_ha
    per_state = np.zeros((len(omega_real), h_ks.shape[0]), dtype=np.float64)
    for state in range(h_ks.shape[0]):
        fit = stable_svd_fit(omega_imag, sigma_ks[:, state, state])
        sigma_real = rational_eval(fit, z_real)
        green_inv = (
            omega_real
            + vxc_ks[state, state]
            + 1j * SHIFT_HA
            - sigma_real
            - h_ks[state, state]
            - exx_ks[state, state]
        )
        per_state[:, state] = np.imag(1.0 / green_inv)
    return -np.sum(per_state[:, keep], axis=1) / (np.pi * HA2EV)


def write_curve(path: Path, columns: list[np.ndarray], header: str) -> None:
    np.savetxt(path, np.column_stack(columns), header=header)


def draw_h2o(energy_ev: np.ndarray, spectra: dict[str, np.ndarray], mu_ev: float, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 18,
            "axes.labelsize": 22,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 16,
            "axes.linewidth": 1.5,
            "lines.linewidth": 2.5,
        }
    )
    fig, ax = plt.subplots(figsize=(8, 6), dpi=220)
    ax.plot(energy_ev, spectra["target"], color="#1f77b4", label="Target")
    ax.plot(energy_ev, spectra["prediction"], color="#ff7f0e", label="Prediction")
    ax.axvline(mu_ev, color="0.45", lw=1.0, ls=":")
    ax.set_xlabel(r"$\omega$ (eV)")
    ax.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    ax.set_xlim(float(energy_ev.min()), float(energy_ev.max()))
    ax.legend(loc="upper left", frameon=True, handlelength=2.3)
    ax.tick_params(direction="out")
    fig.tight_layout(pad=0.8)
    fig.savefig(path, dpi=220)
    plt.close(fig)


FORMULAS = {
    1: r"$(\mathrm{CH_3})_2\mathrm{CHOH}$",
    2: r"$\mathrm{CH_3CH_2CHO}$",
    3: r"$\mathrm{CH_3CH_2CH_2OH}$",
    4: r"$\mathrm{CH_3CH_2OCH_3}$",
}

PANEL_LABELS = {
    1: "a",
    2: "b",
    3: "c",
    4: "d",
}


def draw_qm9_overview(
    curves: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]], path: Path
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 10.0,
            "axes.titlesize": 10.0,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.0,
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 4.8),
        dpi=300,
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.0, "hspace": 0.0},
    )
    all_values = np.concatenate(
        [
            np.concatenate([values for values in spectra.values()])
            for _, spectra in curves.values()
        ]
    )
    global_ymin = min(0.0, float(all_values.min()))
    global_ymax = float(all_values.max())
    global_yrange = max(global_ymax - global_ymin, 1.0e-12)
    shared_ylim = (
        global_ymin,
        global_ymax + 0.10 * global_yrange,
    )
    shared_xlim = (DISPLAY_MIN_EV, DISPLAY_MAX_EV)
    for ax, sid in zip(axes.flat, sorted(curves)):
        energy, spectra = curves[sid]
        ax.plot(
            energy,
            spectra["target"],
            color="#7ACCB5",
            lw=2.4,
            alpha=0.55,
            zorder=1,
            label="GW target",
        )
        ax.plot(
            energy,
            spectra["frequency_conditioned"],
            color="#4c78a8",
            linestyle="--",
            lw=0.75,
            alpha=1.0,
            zorder=3,
            label="Frequency-conditioned",
        )
        ax.plot(
            energy,
            spectra["fixed_frequency"],
            color="#f58518",
            lw=PREDICTION_LINEWIDTH,
            alpha=0.8,
            zorder=2,
            label="Fixed-frequency",
        )
        ax.set_ylim(*shared_ylim)
        ax.set_xlim(*shared_xlim)
        ax.margins(x=0)
        ax.text(
            0.02,
            0.985,
            rf"$\mathbf{{({PANEL_LABELS[sid]})}}\;$" + FORMULAS[sid],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.8},
        )
    for ax in axes.flat:
        ax.label_outer()
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)", fontsize=10.0, labelpad=4.0)
    for ax in axes[1, :]:
        ax.set_xlabel(r"$\omega$ (eV)", fontsize=10.0, labelpad=4.0)
    for ax in axes[:, 1]:
        ax.tick_params(axis="y", left=False, right=False, labelleft=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.6,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.975,
        bottom=0.100,
        top=0.885,
        wspace=0.0,
        hspace=0.0,
    )
    xticks = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.1, 10.0)
    for ax in axes[1, :]:
        ax.set_xticks(xticks)
    fig.canvas.draw()
    for label in axes[1, 0].get_xticklabels():
        if label.get_text() == f"{DISPLAY_MAX_EV:.0f}":
            label.set_visible(False)
    for label in axes[1, 1].get_xticklabels():
        if label.get_text() == f"{DISPLAY_MIN_EV:.0f}":
            label.set_visible(False)
        elif label.get_text() == f"{DISPLAY_MAX_EV:.0f}":
            label.set_ha("right")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_fig4(metadata: dict) -> None:
    structure_dir = FIG4_DATA / "aims_structure_0"
    lb, ub, mu_ha, h_ks, vxc, exx = load_static_matrices(structure_dir)
    omega_imag = np.load(FIG4_DATA / "omega_imag.npy")
    omega_real, energy_ev = make_frequency_grid()
    keep, relative_energy_ev = state_mask(h_ks, mu_ha)
    eigenvec = read_elsi_from_archive(
        structure_dir / "matrix_data.tar.gz", "C_spin_01_kpt_000001.csc"
    )
    arrays = {
        "target": np.load(FIG4_DATA / "self_energy_k_str0_ori.npy").squeeze(0),
        "prediction": np.load(FIG4_DATA / "self_energy_k_str0_pred.npy").squeeze(0),
    }
    spectra = {}
    for label, array in arrays.items():
        sigma_ks = np.asarray(
            [np.conjugate(eigenvec.T) @ matrix @ eigenvec for matrix in array]
        )
        spectra[label] = compute_h2o_spectrum(
            omega_real, omega_imag, sigma_ks, h_ks, vxc, exx, mu_ha, keep
        )
    out_dir = OUT / "figure4"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_curve(
        out_dir / "figure4_state_cutoff_20eV_left_flat.dat",
        [energy_ev, spectra["target"], spectra["prediction"]],
        "energy_eV A_target_eV^-1 A_prediction_eV^-1",
    )
    draw_h2o(
        energy_ev,
        spectra,
        mu_ha * HA2EV,
        out_dir / "figure4_state_cutoff_20eV_left_flat.png",
    )
    selection = []
    for index, rel in enumerate(relative_energy_ev):
        selection.append(
            {
                "state": lb + index + 1,
                "ks_energy_relative_to_mu_eV": float(rel),
                "kept": bool(keep[index]),
            }
        )
    (out_dir / "state_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    metadata["figure4"] = {
        "mu_eV": mu_ha * HA2EV,
        "kept_states": [item["state"] for item in selection if item["kept"]],
        "removed_states": [item["state"] for item in selection if not item["kept"]],
        "curve": str(out_dir / "figure4_state_cutoff_20eV_left_flat.dat"),
        "image": str(out_dir / "figure4_state_cutoff_20eV_left_flat.png"),
    }


def run_fig7(metadata: dict) -> None:
    curves: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    selection_metadata = {}
    for sid in range(1, 5):
        structure_dir = FIG7_DATA / "structures" / f"structure_{sid}"
        lb, ub, mu_ha, h_ks, vxc, exx = load_static_matrices(structure_dir)
        eigenvec = read_elsi_from_archive(
            structure_dir / "matrix_data.tar.gz", "C_spin_01_kpt_000001.csc"
        )
        omega_imag = read_self_energy_grid(structure_dir / "self_energy_grid.dat")
        omega_real, energy_ev = make_frequency_grid()
        keep, relative_energy_ev = state_mask(h_ks, mu_ha)
        arrays = {
            "target": np.load(FIG7_DATA / f"sigmats_str{sid}.npy").squeeze(0),
            "frequency_conditioned": np.load(FIG7_DATA / f"self_energy_k_str{sid}_single.npy").squeeze(0),
            "fixed_frequency": np.load(FIG7_DATA / f"self_energy_k_str{sid}_tot.npy").squeeze(0),
        }
        spectra = {
            label: compute_qm9_spectrum(
                omega_real,
                omega_imag,
                array,
                eigenvec,
                h_ks,
                vxc,
                exx,
                mu_ha,
                keep,
            )
            for label, array in arrays.items()
        }
        curves[sid] = (energy_ev, spectra)
        out_dir = OUT / "figure7"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_curve(
            out_dir / f"structure_{sid}_state_cutoff_20eV_left_flat.dat",
            [energy_ev, spectra["target"], spectra["frequency_conditioned"], spectra["fixed_frequency"]],
            "energy_eV A_target_eV^-1 A_frequency_conditioned_eV^-1 A_fixed_frequency_eV^-1",
        )
        selection_metadata[str(sid)] = {
            "mu_eV": mu_ha * HA2EV,
            "kept_states": [lb + index + 1 for index in range(len(keep)) if keep[index]],
            "removed_states": [lb + index + 1 for index in range(len(keep)) if not keep[index]],
            "relative_ks_energy_eV": [float(value) for value in relative_energy_ev],
        }
    out_dir = OUT / "figure7"
    draw_qm9_overview(curves, out_dir / "figure7_state_cutoff_20eV_left_flat.png")
    draw_qm9_overview(curves, out_dir / "figure7_state_cutoff_20eV_left_flat.pdf")
    (out_dir / "state_selection.json").write_text(json.dumps(selection_metadata, indent=2), encoding="utf-8")
    metadata["figure7"] = {
        "structures": selection_metadata,
        "image": str(out_dir / "figure7_state_cutoff_20eV_left_flat.png"),
        "pdf": str(out_dir / "figure7_state_cutoff_20eV_left_flat.pdf"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = {
        "cutoff_definition": "Keep states with KS energy relative to the FHI-aims chemical potential <= +20 eV; remove only the high-energy unoccupied states.",
        "cutoff_eV": CUTOFF_EV,
        "frequency_window_absolute_eV": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "resolution_eV": RES_EV,
        "broadening_Ha": SHIFT_HA,
        "figure4_ridge_lambda": 1.0e-10,
        "figure7_continuation": "stable SVD rational continuation with 16 parameters",
    }
    run_fig4(metadata)
    run_fig7(metadata)
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
