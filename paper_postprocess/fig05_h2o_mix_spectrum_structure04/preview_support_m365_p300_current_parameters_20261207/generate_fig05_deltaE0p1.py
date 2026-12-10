from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STRICT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = STRICT_ROOT.parent
OUTPUT_ROOT = STRICT_ROOT / "results"
SCAN_ROOT = SOURCE_ROOT / "delta_e_regularization_scan"
sys.path.insert(0, str(SCAN_ROOT))

import grid_scaled_continuation as continuation  # noqa: E402
from grid_scaled_continuation import calculate_causal_spectrum  # noqa: E402
from efficient_continuation import calculate_causal_spectrum  # noqa: E402,F811

scan_input_path = SCAN_ROOT / "scan_fig05_regularization.py"
scan_input_spec = importlib.util.spec_from_file_location("fig05_scan_inputs", scan_input_path)
if scan_input_spec is None or scan_input_spec.loader is None:
    raise ImportError(f"Cannot load figure input loader: {scan_input_path}")
scan_inputs = importlib.util.module_from_spec(scan_input_spec)
scan_input_spec.loader.exec_module(scan_inputs)


HA2EV = 27.21138602
DELTA_E_EV = 0.1
SMOOTHNESS_ALPHA = 1.0e-2
SELF_ENERGY_GAMMA_EV = 0.5
GREEN_FUNCTION_ETA_EV = 0.2
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
STATE_MIN_EV = -35.0
STATE_MAX_EV = 20.0
RES_EV = 0.01
FIGURE_DPI = 300
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
PREDICTION_COLOR = "#ff7f0e"
EXPECTED_STATE_COUNTS = {"dimer": 19, "n3": 27, "n4": 37}


def assert_continuation_parameters() -> None:
    if not np.isclose(DELTA_E_EV, 0.1):
        raise RuntimeError(f"Delta E mismatch: {DELTA_E_EV}")
    if not np.isclose(SMOOTHNESS_ALPHA, 1.0e-2):
        raise RuntimeError(f"Explicit alpha mismatch: {SMOOTHNESS_ALPHA}")
    if not np.isclose(continuation.SELF_ENERGY_BROADENING_EV, SELF_ENERGY_GAMMA_EV):
        raise RuntimeError(
            "gamma mismatch: "
            f"{continuation.SELF_ENERGY_BROADENING_EV} != {SELF_ENERGY_GAMMA_EV}"
        )
    if not np.isclose(continuation.GREEN_FUNCTION_BROADENING_EV, GREEN_FUNCTION_ETA_EV):
        raise RuntimeError(
            "eta mismatch: "
            f"{continuation.GREEN_FUNCTION_BROADENING_EV} != {GREEN_FUNCTION_ETA_EV}"
        )
    # Keep any implicit continuation call in this isolated run on the same alpha.
    continuation.SMOOTHNESS_ALPHA = SMOOTHNESS_ALPHA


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
    source_path = SOURCE_ROOT / "data" / "dimer" / "dimer_structure7_ks.npz"
    source = np.load(source_path)
    mu = float(source["chemical_potential_ha"])
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.5 * RES_EV, RES_EV)
    omega_real_ha = mu + energy_ev / HA2EV
    orbital_energy_ev = (np.real(np.diag(source["h_ks_ha"])) - mu) * HA2EV
    keep_states = (
        (orbital_energy_ev >= STATE_MIN_EV - 1.0e-9)
        & (orbital_energy_ev <= STATE_MAX_EV + 1.0e-9)
    )
    state_indices = np.flatnonzero(keep_states)
    if len(state_indices) != EXPECTED_STATE_COUNTS["dimer"]:
        raise RuntimeError(f"Dimer cutoff retained {len(state_indices)} states")

    def calculate(sigma_key: str) -> tuple[np.ndarray, list[dict[str, float | int]]]:
        return calculate_causal_spectrum(
            omega_real_ha,
            source["omega_imag_ha"],
            source[sigma_key],
            source["h_ks_ha"],
            source["vxc_ks_ha"],
            source["exx_ks_ha"],
            mu,
            keep_states,
            DELTA_E_EV,
            SMOOTHNESS_ALPHA,
        )

    target, target_diagnostics = calculate("sigma_target_ks_ha")
    prediction, prediction_diagnostics = calculate("sigma_prediction_ks_ha")
    return energy_ev, target, prediction, {
        "source": str(source_path),
        "state_selection": "-35 eV <= (epsilon_i - mu) <= 20 eV",
        "state_energy_range_eV": [
            float(np.min(orbital_energy_ev[state_indices])),
            float(np.max(orbital_energy_ev[state_indices])),
        ],
        "retained_state_count": int(len(state_indices)),
        "retained_state_indices_zero_based": state_indices.tolist(),
        "target_mean_fit_error": float(
            np.mean([row["weighted_matsubara_relative_l2"] for row in target_diagnostics])
        ),
        "prediction_mean_fit_error": float(
            np.mean([row["weighted_matsubara_relative_l2"] for row in prediction_diagnostics])
        ),
    }


def recompute_cluster_spectra() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    systems = scan_inputs.load_systems()
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.5 * RES_EV, RES_EV)
    spectra: dict[str, np.ndarray] = {}
    metadata: list[dict[str, object]] = []

    for system_name in ("n3", "n4"):
        system = systems[system_name]
        mu = float(system["mu"])
        omega_real_ha = mu + energy_ev / HA2EV

        orbital_energy_ev = np.asarray(system["energies"], dtype=float)
        matrix_energy_ev = (
            np.real(np.diag(system["h"])) - mu
        ) * HA2EV
        if not np.allclose(orbital_energy_ev, matrix_energy_ev, rtol=0.0, atol=1.0e-8):
            raise RuntimeError(f"{system_name} orbital energies do not match the KS matrix")
        keep_states = (
            (orbital_energy_ev >= STATE_MIN_EV - 1.0e-9)
            & (orbital_energy_ev <= STATE_MAX_EV + 1.0e-9)
        )
        state_indices = np.flatnonzero(keep_states)
        expected_count = EXPECTED_STATE_COUNTS[system_name]
        if len(state_indices) != expected_count:
            raise RuntimeError(
                f"{system_name} cutoff retained {len(state_indices)} states; expected {expected_count}"
            )
        if np.any(orbital_energy_ev[state_indices] < STATE_MIN_EV - 1.0e-9):
            raise RuntimeError(f"{system_name} state cutoff is below -35 eV")
        if np.any(orbital_energy_ev[state_indices] > STATE_MAX_EV + 1.0e-9):
            raise RuntimeError(f"{system_name} state cutoff exceeds 20 eV")

        entry: dict[str, object] = {
            "system": system_name,
            "state_selection": "-35 eV <= (epsilon_i - mu) <= 20 eV",
            "state_count": int(len(state_indices)),
            "state_indices_zero_based": state_indices.tolist(),
            "state_energy_range_eV": [
                float(np.min(orbital_energy_ev[state_indices])),
                float(np.max(orbital_energy_ev[state_indices])),
            ],
            "delta_E_eV": DELTA_E_EV,
            "smoothness_alpha": SMOOTHNESS_ALPHA,
        }
        for model in ("target", "prediction"):
            spectrum, diagnostics = calculate_causal_spectrum(
                omega_real_ha,
                system["omega_imag"],
                system[f"sigma_{model}"],
                system["h"],
                system["vxc"],
                system["exx"],
                mu,
                keep_states,
                DELTA_E_EV,
                SMOOTHNESS_ALPHA,
            )
            if not np.all(np.isfinite(spectrum)):
                raise RuntimeError(f"Non-finite {model} spectrum for {system_name}")
            spectra[f"{system_name}_{model}"] = spectrum
            entry[f"{model}_mean_fit_error"] = float(
                np.mean([row["weighted_matsubara_relative_l2"] for row in diagnostics])
            )
            entry[f"{model}_maximum_fit_error"] = float(
                np.max([row["weighted_matsubara_relative_l2"] for row in diagnostics])
            )
        metadata.append(entry)

    return (
        energy_ev,
        spectra["n3_target"],
        spectra["n3_prediction"],
        spectra["n4_target"],
        spectra["n4_prediction"],
        metadata,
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
    axis.set_ylabel(r"$A(\omega-\mu)$ (eV$^{-1}$)")
    axis.margins(x=0.015)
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
    assert_continuation_parameters()
    configure_style()
    dimer_energy, dimer_target, dimer_prediction, dimer_diagnostics = load_dimer_spectrum()
    scan_energy, n3_target, n3_prediction, n4_target, n4_prediction, scan_metadata = recompute_cluster_spectra()
    if not np.allclose(dimer_energy, scan_energy, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("The dimer and n3/n4 energy grids do not match")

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
    # Avoid a y-tick label outside the last panel overlapping the panel above.
    n4_axis.set_yticks([0.0, 1.0, 2.0, 3.0])
    # Reserve a small right margin so the terminal ``50`` tick label is fully visible.
    figure.subplots_adjust(left=0.18, right=0.965, bottom=0.075, top=0.99)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "fig05_support_m365_p300_current_parameters"
    figure.savefig(stem.with_suffix(".png"), dpi=FIGURE_DPI)
    figure.savefig(stem.with_suffix(".pdf"), dpi=FIGURE_DPI)
    plt.close(figure)

    np.savez_compressed(
        OUTPUT_ROOT / "fig05_strict_spectra.npz",
        energy_ev=dimer_energy,
        dimer_target=dimer_target,
        dimer_prediction=dimer_prediction,
        n3_target=n3_target,
        n3_prediction=n3_prediction,
        n4_target=n4_target,
        n4_prediction=n4_prediction,
    )
    report = {
        "pole_support_eV": [-365.0, 300.0],
        "pole_count": 6651,
        "changed_parameter": "Only pole support changed from [-500,800] to [-365,300] eV; all other physical and plotting parameters retained.",
        "delta_E_eV": DELTA_E_EV,
        "smoothness_alpha": SMOOTHNESS_ALPHA,
        "self_energy_broadening_gamma_eV": SELF_ENERGY_GAMMA_EV,
        "green_function_shift_eta_eV": GREEN_FUNCTION_ETA_EV,
        "energy_window_eV": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "resolution_eV": RES_EV,
        "solver": "Original NNLS objective with scaled second differences; active-set caches plus equivalent sparse convex QP",
        "state_window_eV": [STATE_MIN_EV, STATE_MAX_EV],
        "state_cutoff": "-35 eV <= (epsilon_i - mu) <= 20 eV",
        "dimer": dimer_diagnostics,
        "n3_n4_source": str(scan_inputs.RAW_ROOT),
        "n3_n4_metadata": scan_metadata,
        "outputs": {
            "png": str(stem.with_suffix(".png")),
            "pdf": str(stem.with_suffix(".pdf")),
            "spectra_npz": str(OUTPUT_ROOT / "fig05_strict_spectra.npz"),
        },
    }
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()


