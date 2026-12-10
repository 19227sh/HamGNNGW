from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parent
SCAN_ROOT = SCRIPT_ROOT.parent
FIGURE_ROOT = SCAN_ROOT.parent
OUTPUT_ROOT = SCRIPT_ROOT / "results"
GRID_SCRIPT_ROOT = SCAN_ROOT
sys.path.insert(0, str(GRID_SCRIPT_ROOT))

from grid_scaled_continuation import calculate_causal_spectrum  # noqa: E402


HA2EV = 27.21138602
DELTA_E_EV = 1.0
SMOOTHNESS_ALPHA = 1.0e-3
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
RES_EV = 0.01
FIGURE_DPI = 300
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
PREDICTION_COLOR = "#ff7f0e"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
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
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_dimer_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    source_path = FIGURE_ROOT / "data" / "dimer" / "dimer_structure7_ks.npz"
    source = np.load(source_path)
    mu = float(source["chemical_potential_ha"])
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.5 * RES_EV, RES_EV)
    omega_real_ha = mu + energy_ev / HA2EV
    orbital_energy_ev = (np.real(np.diag(source["h_ks_ha"])) - mu) * HA2EV
    keep_states = orbital_energy_ev <= 20.0 + 1.0e-9

    target, target_diagnostics = calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_target_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep_states,
        DELTA_E_EV,
        SMOOTHNESS_ALPHA,
    )
    prediction, prediction_diagnostics = calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_prediction_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep_states,
        DELTA_E_EV,
        SMOOTHNESS_ALPHA,
    )
    diagnostics = {
        "source": str(source_path),
        "state_selection": "(epsilon_i - mu) <= 20 eV",
        "retained_state_count": int(np.count_nonzero(keep_states)),
        "retained_state_indices_zero_based": np.flatnonzero(keep_states).tolist(),
        "target_mean_fit_error": float(
            np.mean([row["weighted_matsubara_relative_l2"] for row in target_diagnostics])
        ),
        "prediction_mean_fit_error": float(
            np.mean([row["weighted_matsubara_relative_l2"] for row in prediction_diagnostics])
        ),
    }
    return energy_ev, target, prediction, diagnostics


def load_scanned_spectra() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    archive_path = SCRIPT_ROOT / "results" / "full_state_scan_spectra.npz"
    archive = np.load(archive_path)
    energy_ev = archive["energy_ev"]
    return (
        energy_ev,
        archive["n3_target_d1_a1e-03"],
        archive["n3_prediction_d1_a1e-03"],
        archive["n4_target_d1_a1e-03"],
        archive["n4_prediction_d1_a1e-03"],
    )


def draw_spectrum(
    axis: plt.Axes,
    energy_ev: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    panel_label: str,
    show_legend: bool,
) -> None:
    axis.plot(energy_ev, target, color=TARGET_COLOR, lw=1.8, alpha=TARGET_ALPHA, label="Target")
    axis.plot(energy_ev, prediction, color=PREDICTION_COLOR, lw=1.0, label="Prediction")
    axis.set_xlim(DISPLAY_MIN_EV, DISPLAY_MAX_EV)
    axis.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40, 50])
    axis.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    axis.tick_params(direction="out")
    axis.text(0.96, 0.92, panel_label, transform=axis.transAxes, ha="right", va="top")
    if show_legend:
        axis.legend(
            loc="upper left",
            frameon=True,
            handlelength=2.3,
            borderpad=0.35,
            labelspacing=0.2,
            handletextpad=0.5,
            fontsize=LEGEND_SIZE,
        )


def main() -> None:
    configure_style()
    dimer_energy, dimer_target, dimer_prediction, dimer_diagnostics = load_dimer_spectrum()
    scan_energy, n3_target, n3_prediction, n4_target, n4_prediction = load_scanned_spectra()
    if not np.array_equal(dimer_energy, scan_energy):
        raise ValueError("The dimer and n3/n4 energy grids do not match")

    figure = plt.figure(figsize=(3.35, 5.8), dpi=FIGURE_DPI)
    grid = figure.add_gridspec(3, 1, hspace=0.0, height_ratios=[1.0, 1.0, 1.0])
    dimer_axis = figure.add_subplot(grid[0, 0])
    n3_axis = figure.add_subplot(grid[1, 0], sharex=dimer_axis)
    n4_axis = figure.add_subplot(grid[2, 0], sharex=dimer_axis)

    draw_spectrum(dimer_axis, dimer_energy, dimer_target, dimer_prediction, r"(a) $(\mathrm{H_2O})_2$", True)
    draw_spectrum(n3_axis, scan_energy, n3_target, n3_prediction, r"(b) $(\mathrm{H_2O})_3$", False)
    draw_spectrum(n4_axis, scan_energy, n4_target, n4_prediction, r"(c) $(\mathrm{H_2O})_4$", False)

    dimer_axis.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)
    n3_axis.xaxis.set_ticks_position("top")
    n3_axis.tick_params(
        axis="x", which="both", top=True, bottom=False,
        labeltop=False, labelbottom=False, length=3.0, width=0.7,
        direction="in",
    )
    n4_axis.xaxis.set_ticks_position("both")
    n4_axis.tick_params(
        axis="x", which="both", top=True, bottom=True,
        labeltop=False, labelbottom=True, length=3.0, width=0.7,
        direction="out",
    )
    for tick in n4_axis.xaxis.get_major_ticks() + n4_axis.xaxis.get_minor_ticks():
        tick.tick2line.set_marker(3)
    n4_axis.set_xlabel(r"$\omega-\mu$ (eV)")

    dimer_axis.set_ylim(0.0, 1.08 * max(dimer_target.max(), dimer_prediction.max()))
    n3_axis.set_ylim(0.0, 1.08 * max(n3_target.max(), n3_prediction.max()))
    n4_axis.set_ylim(0.0, 1.08 * max(n4_target.max(), n4_prediction.max()))
    figure.subplots_adjust(left=0.18, right=0.995, bottom=0.075, top=0.99)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "fig05_alpha1e-3_deltaE1eV_preview"
    figure.savefig(stem.with_suffix(".png"), dpi=FIGURE_DPI)
    figure.savefig(stem.with_suffix(".pdf"), dpi=FIGURE_DPI)
    plt.close(figure)

    report = {
        "delta_E_eV": DELTA_E_EV,
        "smoothness_alpha": SMOOTHNESS_ALPHA,
        "self_energy_broadening_gamma_eV": 0.5,
        "green_function_shift_eta_eV": 0.2,
        "energy_window_eV": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "resolution_eV": RES_EV,
        "dimer": dimer_diagnostics,
        "n3_n4_source": str(SCRIPT_ROOT / "results" / "full_state_scan_spectra.npz"),
        "outputs": {"png": str(stem.with_suffix(".png")), "pdf": str(stem.with_suffix(".pdf"))},
    }
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
