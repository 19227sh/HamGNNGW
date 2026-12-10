from __future__ import annotations

import csv
import json
import re
import shutil
import struct
import tarfile
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
STRUCTURE_ID = int(re.search(r"structure(\d+)", ROOT.name).group(1))
VENDOR = ROOT / "scripts" / "vendor"
COMMON = Path(__file__).resolve().parents[2] / 'common'
PAPER_FIG05 = ROOT.parent / "fig04_h2o_trace"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(COMMON))

from rebuild_same_source_ac import (  # noqa: E402
    HA2EV,
    get_ks_matrix,
    read_self_energy_binary,
)
from causal_spectral_continuation import (  # noqa: E402
    calculate_causal_spectrum,
    method_parameters,
)
from plot_style import apply_paper_style  # noqa: E402


SELF_ENERGY_BROADENING_EV = 0.5
GREEN_FUNCTION_SHIFT_EV = 0.2
RES_EV = 0.01
# The water-cluster panels use one relative-to-chemical-potential window.
# Keep a 5 eV buffer when selecting KS states so the plotted window is not
# artificially truncated at either edge.
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
STATE_MIN_EV = -35.0
STATE_MAX_EV = 35.0
FIGSIZE = (3.35, 7.05)
DPI = 300
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8
TRACE_COLORS = OrderedDict(
    [("H2O", "#4c78a8"), ("(H2O)2", "#009e73"), ("(H2O)3", "#c44e52"), ("(H2O)4", "#8063b8")]
)
SPECTRUM_TARGET_COLOR = "#4f8fbd"
SPECTRUM_TARGET_ALPHA = 0.82
SPECTRUM_PREDICTION_COLOR = "#ff7f0e"


def formatted_system_label(system: str) -> str:
    return {
        "H2O": r"$\mathrm{H_2O}$",
        "(H2O)2": r"$(\mathrm{H_2O})_2$",
        "(H2O)3": r"$(\mathrm{H_2O})_3$",
        "(H2O)4": r"$(\mathrm{H_2O})_4$",
    }[system]


def compute_causal_pair(
    omega_real,
    omega_imag,
    target_sigma,
    prediction_sigma,
    h_ks,
    vxc_ks,
    exx_ks,
    mu,
    keep_states,
):
    """Continue target and prediction with the shared causal NNLS method."""
    kwargs = {
        "self_energy_broadening_ev": SELF_ENERGY_BROADENING_EV,
        "green_function_broadening_ev": GREEN_FUNCTION_SHIFT_EV,
    }
    target, target_diagnostics = calculate_causal_spectrum(
        omega_real,
        omega_imag,
        target_sigma,
        h_ks,
        vxc_ks,
        exx_ks,
        mu,
        keep_states,
        **kwargs,
    )
    prediction, prediction_diagnostics = calculate_causal_spectrum(
        omega_real,
        omega_imag,
        prediction_sigma,
        h_ks,
        vxc_ks,
        exx_ks,
        mu,
        keep_states,
        **kwargs,
    )
    return target, prediction, target_diagnostics, prediction_diagnostics


def read_elsi_dense(archive: Path, filename: str) -> np.ndarray:
    with tarfile.open(archive, "r:gz") as handle:
        member = handle.extractfile(f"matrix_data/{filename}")
        if member is None:
            raise FileNotFoundError(filename)
        data = member.read()
    header = struct.unpack("<16q", data[:128])
    n_basis, nnz, matrix_type = int(header[3]), int(header[5]), int(header[2])
    col_ptr = np.frombuffer(data, dtype="<i8", count=n_basis, offset=128).astype(np.int64)
    row_offset = 128 + 8 * n_basis
    row_idx = np.frombuffer(data, dtype="<i4", count=nnz, offset=row_offset).astype(np.int64) - 1
    value_offset = row_offset + 4 * nnz
    if matrix_type == 0:
        values = np.frombuffer(data, dtype="<f8", count=nnz, offset=value_offset)
    else:
        raw = np.frombuffer(data, dtype="<f8", count=2 * nnz, offset=value_offset)
        values = raw[0::2] + 1j * raw[1::2]
    col_ptr = np.r_[col_ptr, nnz + 1] - 1
    matrix = np.zeros((n_basis, n_basis), dtype=np.result_type(values, np.complex128))
    for col in range(n_basis):
        matrix[row_idx[col_ptr[col] : col_ptr[col + 1]], col] = values[col_ptr[col] : col_ptr[col + 1]]
    return matrix


def load_static(static: Path):
    text = (static / "job.log").read_text(encoding="utf-8", errors="replace")
    mu_matches = re.findall(r"Chemical\s+potential\s*\(Fermi level\):\s*([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s*eV", text, flags=re.I)
    state_matches = re.findall(r"Actual lower/upper states to compute self-energy:\s*(\d+)\s+(\d+)", text)
    if not mu_matches or not state_matches:
        raise ValueError("Could not parse chemical potential/state limits")
    mu = float(mu_matches[-1]) / HA2EV
    lower, upper = int(state_matches[-1][0]) - 1, int(state_matches[-1][1])
    archive = static / "matrix_data.tar.gz"
    eigenvec = read_elsi_dense(archive, "C_spin_01_kpt_000001.csc")
    h_nao = read_elsi_dense(archive, "H_spin_01_kpt_000001.csc")
    exx = read_elsi_dense(archive, "exact_x_matr_spin_1_kpt_000001.csc")
    vxc = read_elsi_dense(archive, "xc_matr_spin_1_kpt_000001.csc")
    h_ks = np.conjugate(eigenvec.T) @ h_nao @ eigenvec
    return mu, eigenvec, h_ks[lower:upper, lower:upper], exx, vxc


def load_causal_spectrum(path: Path):
    archive = np.load(path)
    return {
        "energy_ev": archive["omega_ev"],
        "target": archive["target"],
        "prediction": archive["prediction"],
        "n_kept": int(archive["n_states"]),
        "n_total": int(archive["n_states"]),
    }


def select_valence_states(h_ks: np.ndarray, mu_ha: float) -> tuple[np.ndarray, np.ndarray]:
    """Select KS states in the common [-35, 35] eV window around mu."""
    energies_ev = np.real(np.diag(h_ks)) * HA2EV - float(mu_ha) * HA2EV
    keep = (energies_ev >= STATE_MIN_EV) & (energies_ev <= STATE_MAX_EV)
    if not np.any(keep):
        raise ValueError("The requested valence-state window selected no KS states")
    return keep, energies_ev


def load_trace():
    old_path = PAPER_FIG05 / "data" / "trace" / "figure5_candidate_nao_re_trace_ev.csv"
    data = OrderedDict()
    with old_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            system = row["system"]
            data.setdefault(system, {"omega_ev": [], "target": [], "prediction": []})
            data[system]["omega_ev"].append(float(row["omega_ha"]) * HA2EV)
            data[system]["target"].append(float(row["target_re_trace_nao_ev"]))
            data[system]["prediction"].append(float(row["prediction_re_trace_nao_ev"]))

    current_n3 = ROOT / "data" / "trace" / "n3_trace_current.csv"
    if current_n3.exists():
        with current_n3.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        data["(H2O)3"] = {
            "omega_ev": [float(r["omega_ev"]) for r in rows],
            "target": [float(r["target_trace_ev"]) for r in rows],
            "prediction": [float(r["prediction_trace_ev"]) for r in rows],
        }

    replacement = ROOT / "data" / "trace" / f"n4_structure{STRUCTURE_ID}_trace_threeway.csv"
    with replacement.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    data["(H2O)4"] = {
        "omega_ev": [float(r["omega_ev"]) for r in rows],
        "target": [float(r["target_re_ev"]) for r in rows],
        "prediction": [float(r["oriental_re_ev"]) for r in rows],
    }
    merged = ROOT / "data" / "trace" / "figure5_trace_data.csv"
    with merged.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system", "omega_ev", "target_trace_ev", "prediction_trace_ev"])
        for system, values in data.items():
            for x, y, z in zip(values["omega_ev"], values["target"], values["prediction"]):
                writer.writerow([system, x, y, z])
    return data


def draw_trace(axis, data, xlim):
    for system, values in data.items():
        color = TRACE_COLORS[system]
        omega = np.asarray(values["omega_ev"])
        target = np.asarray(values["target"])
        prediction = np.asarray(values["prediction"])
        mask = (omega >= xlim[0]) & (omega <= xlim[1])
        axis.plot(omega[mask], target[mask], color=color, lw=1.35, marker="o", markersize=3.0)
        axis.plot(omega[mask], prediction[mask], color=color, lw=1.35, marker="s", markersize=2.8, markerfacecolor="white", markeredgewidth=0.9, alpha=0.94)
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
    axis.xaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10.0))
    axis.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    axis.set_xlim(*xlim)
    axis.set_ylabel(r"$\mathrm{Tr}\,\mathrm{Re}\,\Sigma(i\omega)$ (eV)", fontsize=FONT_SIZE)
    axis.tick_params(direction="out", labelsize=TICK_SIZE)
    axis.text(0.975, 0.08, "(a)", transform=axis.transAxes, ha="right", va="bottom", fontsize=FONT_SIZE)
    axis.legend(handles=[
        Line2D([0], [0], color="black", lw=1.35, marker="o", markersize=3.0, label="Target"),
        Line2D([0], [0], color="black", lw=1.35, marker="s", markersize=2.8, markerfacecolor="white", markeredgewidth=0.9, label="Prediction"),
    ], loc="lower left", frameon=True, fontsize=LEGEND_SIZE, handlelength=2.0, borderpad=0.35, labelspacing=0.25, handletextpad=0.55)


def draw_spectrum(axis, spectrum, panel_label, xlim, show_legend):
    axis.plot(spectrum["energy_ev"], spectrum["target"], color=SPECTRUM_TARGET_COLOR, lw=1.8, alpha=SPECTRUM_TARGET_ALPHA, label="Target", zorder=2)
    axis.plot(spectrum["energy_ev"], spectrum["prediction"], color=SPECTRUM_PREDICTION_COLOR, lw=1.0, label="Prediction", zorder=3)
    axis.set_xlim(*xlim)
    axis.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40, 50])
    axis.set_xlabel(r"$\omega$ (eV)", fontsize=FONT_SIZE)
    axis.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)", fontsize=FONT_SIZE)
    axis.tick_params(direction="out", labelsize=TICK_SIZE)
    axis.text(0.96, 0.08, panel_label, transform=axis.transAxes, ha="right", va="bottom", fontsize=FONT_SIZE)
    if show_legend:
        axis.legend(loc="upper left", frameon=True, handlelength=2.3, borderpad=0.35, labelspacing=0.2, handletextpad=0.5, fontsize=LEGEND_SIZE)


def main():
    static = ROOT / "data" / "static" / f"structure_{STRUCTURE_ID}"
    matrices = ROOT / "data" / "matrices" / f"structure_{STRUCTURE_ID}"
    spectra_dir = ROOT / "data" / "spectra"
    # The trimer source is kept locally so this Figure 5 variant is fully
    # reproducible without referring to the older archive directory.
    n3_matrices = ROOT / "data" / "matrices" / "n3_mixed73_source11"
    n3_static = ROOT / "data" / "static" / "n3_structure_11"
    n3_target_ks = np.load(n3_matrices / "self_energy_ks_target.npy")
    n3_prediction_ks = np.load(n3_matrices / "self_energy_ks_prediction.npy")
    n3_omega_imag = np.load(n3_matrices / "omega_imag.npy")
    n3_mu, _, n3_h_ks, n3_exx_ks, n3_vxc_ks = load_static(n3_static)
    n3_keep, n3_energies_ev = select_valence_states(n3_h_ks, n3_mu)

    target_nao = np.load(matrices / "target_nao.npy")
    prediction_nao = np.load(matrices / "prediction_nao.npy")
    mu, eigenvec, h_ks, exx_ks, vxc_ks = load_static(static)
    target_ks = np.asarray([get_ks_matrix(eigenvec, m) for m in target_nao])
    prediction_ks = np.asarray([get_ks_matrix(eigenvec, m) for m in prediction_nao])
    omega_imag = read_self_energy_binary(str(static / "self_energy_grid.dat"))
    n4_keep, n4_energies_ev = select_valence_states(h_ks, mu)
    # omega_ev is the plotted relative coordinate. The continuation routine
    # expects absolute Hartree energies and subtracts mu internally.
    omega_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + RES_EV * 0.5, RES_EV)
    n3_omega_real = n3_mu + omega_ev / HA2EV
    n4_omega_real = mu + omega_ev / HA2EV
    n3_target, n3_prediction, n3_target_diag, n3_prediction_diag = compute_causal_pair(
        n3_omega_real,
        n3_omega_imag,
        n3_target_ks,
        n3_prediction_ks,
        n3_h_ks,
        n3_vxc_ks,
        n3_exx_ks,
        n3_mu,
        n3_keep,
    )
    n4_target, n4_prediction, n4_target_diag, n4_prediction_diag = compute_causal_pair(
        n4_omega_real,
        omega_imag,
        target_ks,
        prediction_ks,
        h_ks,
        vxc_ks,
        exx_ks,
        mu,
        n4_keep,
    )
    n3_archive = spectra_dir / "n3_causal_shift0p2eV_valence35eV.npz"
    n4_archive = spectra_dir / f"n4_structure{STRUCTURE_ID}_causal_shift0p2eV_valence35eV.npz"
    np.savez_compressed(n3_archive, omega_ev=omega_ev, target=n3_target, prediction=n3_prediction, n_states=np.int64(n3_keep.sum()))
    np.savez_compressed(n4_archive, omega_ev=omega_ev, target=n4_target, prediction=n4_prediction, n_states=np.int64(n4_keep.sum()))
    n3 = {"energy_ev": omega_ev, "target": n3_target, "prediction": n3_prediction, "n_kept": int(n3_keep.sum()), "n_total": int(n3_keep.size)}
    n4 = {"energy_ev": omega_ev, "target": n4_target, "prediction": n4_prediction, "n_kept": int(n4_keep.sum()), "n_total": int(n4_keep.size)}
    np.savetxt(spectra_dir / "n3_causal_shift0p2eV_valence35eV.dat", np.column_stack([omega_ev, n3_target, n3_prediction]), header="omega_minus_mu_ev target_spectral_function_ev^-1 prediction_spectral_function_ev^-1")
    np.savetxt(spectra_dir / f"n4_structure{STRUCTURE_ID}_causal_shift0p2eV_valence35eV.dat", np.column_stack([omega_ev, n4_target, n4_prediction]), header="omega_minus_mu_ev target_spectral_function_ev^-1 prediction_spectral_function_ev^-1")
    trace = load_trace()
    trace_xlim = (0.01528400253862803, 10000.0)
    n3_y_max = float(max(np.max(n3["target"]), np.max(n3["prediction"])))
    n4_y_max = float(max(np.max(n4["target"]), np.max(n4["prediction"])))
    apply_paper_style(**{"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE, "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE, "legend.fontsize": LEGEND_SIZE, "axes.linewidth": 0.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3.0, "ytick.major.size": 3.0})
    figure = plt.figure(figsize=FIGSIZE, dpi=DPI)
    outer = figure.add_gridspec(2, 1, height_ratios=[1.0, 1.65], hspace=0.14)
    trace_axis = figure.add_subplot(outer[0, 0])
    spec_grid = outer[1, 0].subgridspec(2, 1, hspace=0.08)
    n3_axis = figure.add_subplot(spec_grid[0, 0])
    n4_axis = figure.add_subplot(spec_grid[1, 0], sharex=n3_axis)
    draw_trace(trace_axis, trace, trace_xlim)
    trace_axis.set_xlabel(r"$\omega$ (eV)", fontsize=FONT_SIZE)
    figure.legend(handles=[Line2D([0], [0], color=c, lw=1.8, label=formatted_system_label(s)) for s, c in TRACE_COLORS.items()], loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=2, frameon=False, fontsize=LEGEND_SIZE, columnspacing=1.0, handlelength=2.0)
    draw_spectrum(n3_axis, n3, r"(b) $(\mathrm{H_2O})_3$", (DISPLAY_MIN_EV, DISPLAY_MAX_EV), True)
    draw_spectrum(n4_axis, n4, r"(c) $(\mathrm{H_2O})_4$", (DISPLAY_MIN_EV, DISPLAY_MAX_EV), False)
    n3_axis.tick_params(axis="x", bottom=False, labelbottom=False)
    n3_axis.set_xlabel("")
    n3_axis.set_ylim(0.0, n3_y_max * 1.08)
    n4_axis.set_ylim(0.0, n4_y_max * 1.08)
    n4_axis.tick_params(axis="y", left=True, labelleft=True)
    figure.subplots_adjust(left=0.18, right=0.995, bottom=0.08, top=0.93, hspace=0.0)
    out_stem = ROOT / "final" / f"fig05_h2o_mix_structure{STRUCTURE_ID}_valence35eV_relmu"
    figure.savefig(out_stem.with_suffix(".png"), dpi=DPI, bbox_inches=None)
    figure.savefig(out_stem.with_suffix(".pdf"), bbox_inches=None)
    plt.close(figure)
    summary = {
        "structure_id": STRUCTURE_ID,
        "static_dir": str(static),
        "n3_static_dir": str(n3_static),
        "n3_states_total": int(n3_keep.size),
        "n4_states_total": int(n4_keep.size),
        "n3_states_kept": int(n3_keep.sum()),
        "n4_states_kept": int(n4_keep.sum()),
        "state_selection": {
            "energy_reference": "epsilon_i - mu",
            "window_eV": [STATE_MIN_EV, STATE_MAX_EV],
            "n3_kept_one_based": (np.flatnonzero(n3_keep) + 1).tolist(),
            "n4_kept_one_based": (np.flatnonzero(n4_keep) + 1).tolist(),
            "n3_state_energy_relative_eV": n3_energies_ev[n3_keep].tolist(),
            "n4_state_energy_relative_eV": n4_energies_ev[n4_keep].tolist(),
        },
        "analytic_continuation": method_parameters(
            self_energy_broadening_ev=SELF_ENERGY_BROADENING_EV,
            green_function_broadening_ev=GREEN_FUNCTION_SHIFT_EV,
        ),
        "shift_eV": GREEN_FUNCTION_SHIFT_EV,
        "energy_coordinate": "omega_minus_mu_eV",
        "spectrum_xlim_ev": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "trace_source": str(ROOT / "data" / "trace" / "figure5_trace_data.csv"),
        "n3_archive": str(n3_archive),
        "n4_archive": str(n4_archive),
        "diagnostics": {
            "n3_target": n3_target_diag,
            "n3_prediction": n3_prediction_diag,
            "n4_target": n4_target_diag,
            "n4_prediction": n4_prediction_diag,
        },
        "figure_png": str(out_stem.with_suffix(".png")),
        "figure_pdf": str(out_stem.with_suffix(".pdf")),
    }
    (ROOT / "final" / f"fig05_h2o_mix_structure{STRUCTURE_ID}_valence35eV_relmu.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
