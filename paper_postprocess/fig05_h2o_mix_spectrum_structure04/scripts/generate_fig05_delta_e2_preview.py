from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


SCRIPT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = SCRIPT_ROOT.parent
RAW_ROOT = Path(__file__).resolve().parents[2] / 'fig05_h2o_mix_structure04'
OUTPUT_ROOT = SOURCE_ROOT / "output" / "delta_e_2eV_preview"
DIMER_PATH = SOURCE_ROOT / "data" / "dimer" / "dimer_structure7_ks.npz"
HA2EV = 27.21138602
DELTA_E_EV = 2.0
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
RES_EV = 0.01
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8
FIGURE_DPI = 300
TRACE_XMIN = 0.01528400253862803
TRACE_XMAX = 10000.0
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
PREDICTION_COLOR = "#ff7f0e"
TRACE_COLORS = OrderedDict(
    [
        ("H2O", "#4c78a8"),
        ("(H2O)2", "#009e73"),
        ("(H2O)3", "#c44e52"),
        ("(H2O)4", "#8063b8"),
    ]
)

sys.path.insert(0, str(SCRIPT_ROOT))
from plot_style import apply_paper_style  # noqa: E402


VARIANT_SCRIPT = RAW_ROOT / "scripts" / "generate_fig05_variant.py"
variant_spec = importlib.util.spec_from_file_location("fig05_raw_variant", VARIANT_SCRIPT)
if variant_spec is None or variant_spec.loader is None:
    raise ImportError(f"Cannot load {VARIANT_SCRIPT}")
variant = importlib.util.module_from_spec(variant_spec)
variant_spec.loader.exec_module(variant)

import causal_spectral_continuation as continuation  # noqa: E402


def load_trace() -> OrderedDict[str, dict[str, list[float]]]:
    path = SOURCE_ROOT / "data" / "trace" / "figure5_trace_data.csv"
    data: OrderedDict[str, dict[str, list[float]]] = OrderedDict()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            system = row["system"]
            data.setdefault(system, {"omega": [], "target": [], "prediction": []})
            data[system]["omega"].append(float(row["omega_ev"]))
            data[system]["target"].append(float(row["target_trace_ev"]))
            data[system]["prediction"].append(float(row["prediction_trace_ev"]))
    return data


def select_states(h_ks: np.ndarray, mu: float) -> np.ndarray:
    relative_energy_ev = (np.real(np.diag(h_ks)) - mu) * HA2EV
    return relative_energy_ev <= 20.0 + 1.0e-9


def calculate_dimer() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.load(DIMER_PATH)
    mu = float(source["chemical_potential_ha"])
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.005, RES_EV)
    omega_real_ha = mu + energy_ev / HA2EV
    keep = select_states(source["h_ks_ha"], mu)
    target, _ = continuation.calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_target_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep,
        self_energy_broadening_ev=0.5,
        green_function_broadening_ev=0.2,
    )
    prediction, _ = continuation.calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_prediction_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep,
        self_energy_broadening_ev=0.5,
        green_function_broadening_ev=0.2,
    )
    return energy_ev, target, prediction


def calculate_cluster_spectra() -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, object]]:
    n3_matrices = RAW_ROOT / "data" / "matrices" / "n3_mixed73_source11"
    n3_static = RAW_ROOT / "data" / "static" / "n3_structure_11"
    n4_matrices = RAW_ROOT / "data" / "matrices" / "structure_4"
    n4_static = RAW_ROOT / "data" / "static" / "structure_4"

    n3_target = np.load(n3_matrices / "self_energy_ks_target.npy")
    n3_prediction = np.load(n3_matrices / "self_energy_ks_prediction.npy")
    n3_omega_imag = np.load(n3_matrices / "omega_imag.npy")
    n3_mu, _, n3_h, n3_exx, n3_vxc = variant.load_static(n3_static)
    n3_keep, _ = variant.select_valence_states(n3_h, n3_mu)

    target_nao = np.load(n4_matrices / "target_nao.npy")
    prediction_nao = np.load(n4_matrices / "prediction_nao.npy")
    n4_mu, eigenvec, n4_h, n4_exx, n4_vxc = variant.load_static(n4_static)
    n4_target = np.asarray([variant.get_ks_matrix(eigenvec, matrix) for matrix in target_nao])
    n4_prediction = np.asarray([variant.get_ks_matrix(eigenvec, matrix) for matrix in prediction_nao])
    n4_omega_imag = variant.read_self_energy_binary(str(n4_static / "self_energy_grid.dat"))
    n4_keep, _ = variant.select_valence_states(n4_h, n4_mu)

    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + RES_EV * 0.5, RES_EV)
    n3_target_out, n3_prediction_out, n3_tdiag, n3_pdiag = variant.compute_causal_pair(
        n3_mu + energy_ev / HA2EV,
        n3_omega_imag,
        n3_target,
        n3_prediction,
        n3_h,
        n3_vxc,
        n3_exx,
        n3_mu,
        n3_keep,
    )
    n4_target_out, n4_prediction_out, n4_tdiag, n4_pdiag = variant.compute_causal_pair(
        n4_mu + energy_ev / HA2EV,
        n4_omega_imag,
        n4_target,
        n4_prediction,
        n4_h,
        n4_vxc,
        n4_exx,
        n4_mu,
        n4_keep,
    )
    return energy_ev, {
        "n3_target": n3_target_out,
        "n3_prediction": n3_prediction_out,
        "n4_target": n4_target_out,
        "n4_prediction": n4_prediction_out,
    }, {
        "n3_target_diagnostics": n3_tdiag,
        "n3_prediction_diagnostics": n3_pdiag,
        "n4_target_diagnostics": n4_tdiag,
        "n4_prediction_diagnostics": n4_pdiag,
        "n3_state_count": int(np.count_nonzero(n3_keep)),
        "n4_state_count": int(np.count_nonzero(n4_keep)),
    }


def draw_trace(axis: plt.Axes, data: OrderedDict[str, dict[str, list[float]]]) -> None:
    for system, values in data.items():
        color = TRACE_COLORS[system]
        omega = np.asarray(values["omega"])
        mask = (omega >= TRACE_XMIN) & (omega <= TRACE_XMAX)
        axis.plot(omega[mask], np.asarray(values["target"])[mask], color=color, lw=1.35, marker="o", markersize=3.0)
        axis.plot(omega[mask], np.asarray(values["prediction"])[mask], color=color, lw=1.35, marker="s", markersize=2.8, markerfacecolor="white", markeredgewidth=0.9, alpha=0.94)
    axis.set_xscale("log")
    axis.set_xlim(TRACE_XMIN, TRACE_XMAX)
    axis.set_xlabel(r"$\omega$ (eV)")
    axis.set_ylabel(r"$\mathrm{Tr}\,\mathrm{Re}\,\Sigma(i\omega)$ (eV)")
    axis.tick_params(direction="out")
    axis.legend(handles=[
        Line2D([0], [0], color="black", lw=1.35, marker="o", markersize=3.0, label="Target"),
        Line2D([0], [0], color="black", lw=1.35, marker="s", markersize=2.8, markerfacecolor="white", markeredgewidth=0.9, label="Prediction"),
    ], loc="lower left", frameon=True, fontsize=LEGEND_SIZE, handlelength=2.0, borderpad=0.35, labelspacing=0.25, handletextpad=0.55)


def draw_spectrum(axis: plt.Axes, energy: np.ndarray, target: np.ndarray, prediction: np.ndarray, panel_label: str, show_legend: bool) -> None:
    axis.plot(energy, target, color=TARGET_COLOR, lw=1.8, alpha=TARGET_ALPHA, label="Target")
    axis.plot(energy, prediction, color=PREDICTION_COLOR, lw=1.0, label="Prediction")
    axis.set_xlim(DISPLAY_MIN_EV, DISPLAY_MAX_EV)
    axis.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40, 50])
    axis.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    axis.tick_params(direction="out")
    axis.text(0.96, 0.92, panel_label, transform=axis.transAxes, ha="right", va="top")
    if show_legend:
        axis.legend(loc="upper left", frameon=True, handlelength=2.3, borderpad=0.35, labelspacing=0.2, handletextpad=0.5, fontsize=LEGEND_SIZE)


def main() -> None:
    continuation.POLE_STEP_EV = DELTA_E_EV
    energy_ev, spectra, diagnostics = calculate_cluster_spectra()
    dimer_energy, dimer_target, dimer_prediction = calculate_dimer()
    apply_paper_style(**{
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
    })
    figure = plt.figure(figsize=(3.35, 5.8), dpi=FIGURE_DPI)
    grid = figure.add_gridspec(3, 1, hspace=0.0, height_ratios=[1.0, 1.0, 1.0])
    dimer_axis = figure.add_subplot(grid[0, 0])
    n3_axis = figure.add_subplot(grid[1, 0], sharex=dimer_axis)
    n4_axis = figure.add_subplot(grid[2, 0], sharex=dimer_axis)
    draw_spectrum(dimer_axis, dimer_energy, dimer_target, dimer_prediction, r"(a) $(\mathrm{H_2O})_2$", True)
    draw_spectrum(n3_axis, energy_ev, spectra["n3_target"], spectra["n3_prediction"], r"(b) $(\mathrm{H_2O})_3$", False)
    draw_spectrum(n4_axis, energy_ev, spectra["n4_target"], spectra["n4_prediction"], r"(c) $(\mathrm{H_2O})_4$", False)
    dimer_axis.tick_params(axis="x", bottom=False, labelbottom=False)
    dimer_axis.set_xlabel("")
    n3_axis.tick_params(axis="x", bottom=False, labelbottom=False)
    n3_axis.set_xlabel("")
    n4_axis.set_xlabel(r"$\omega-\mu$ (eV)")
    n3_axis.set_ylim(0.0, 1.08 * max(spectra["n3_target"].max(), spectra["n3_prediction"].max()))
    n4_axis.set_ylim(0.0, 1.08 * max(spectra["n4_target"].max(), spectra["n4_prediction"].max()))
    dimer_axis.set_ylim(0.0, 1.08 * max(dimer_target.max(), dimer_prediction.max()))
    figure.subplots_adjust(left=0.18, right=0.995, bottom=0.075, top=0.99)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "fig05_h2o_dimer_n3_n4_structure4_deltaE2eV_preview"
    figure.savefig(stem.with_suffix(".png"), dpi=FIGURE_DPI)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)
    np.savez_compressed(OUTPUT_ROOT / "fig05_deltaE2eV_spectra.npz", energy_ev=energy_ev, **spectra)
    report = {
        "delta_E_eV": DELTA_E_EV,
        "self_energy_broadening_gamma_eV": 0.5,
        "green_function_shift_eta_eV": 0.2,
        "figure_size_inch": [3.35, 5.8],
        "png": str(stem.with_suffix(".png")),
        "pdf": str(stem.with_suffix(".pdf")),
        "diagnostics": diagnostics,
    }
    (OUTPUT_ROOT / "fig05_deltaE2eV_preview.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))
    print(OUTPUT_ROOT / "fig05_deltaE2eV_preview.json")


if __name__ == "__main__":
    main()
