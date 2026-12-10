from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = SCRIPT_ROOT.parent
COMMON_ROOT = FIGURE_ROOT.parent / "common"
sys.path.insert(0, str(COMMON_ROOT))

from plot_style import apply_paper_style  # noqa: E402
import causal_spectral_continuation as continuation  # noqa: E402
from causal_spectral_continuation import (  # noqa: E402
    SELF_ENERGY_BROADENING_EV,
    calculate_causal_spectrum,
    method_parameters,
)


SOURCE_PATH = FIGURE_ROOT / "data" / "h2o_fig3_source_data.npz"
OUTPUT_ROOT = FIGURE_ROOT / "output"
HA2EV = 27.21138602
# Figure 3 uses the same causal NNLS continuation as Figure 4.  In the
# retarded Green function, the requested plotted shift is eta = 0.2 eV;
# retain the continuation's self-energy broadening gamma = 0.5 eV.
SHIFT_EV = 0.2
GREEN_FUNCTION_BROADENING_EV = SHIFT_EV
BROADENING_HA = GREEN_FUNCTION_BROADENING_EV / HA2EV
ENERGY_STEP_EV = 0.01
DELTA_E_EV = 1.0
STATE_CUTOFF_EV = 20.0
XMIN_EV = -40.0
XMAX_EV = 35.0


def select_frequency_indices(n_available: int, n_selected: int) -> np.ndarray:
    if n_selected > n_available:
        raise ValueError(f"Cannot select {n_selected} points from {n_available}")
    if n_selected == n_available:
        return np.arange(n_available, dtype=int)
    return np.floor(np.linspace(0, n_available - 1, n_selected)).astype(int)


def state_mask(
    h_ks_ha: np.ndarray,
    chemical_potential_ha: float,
) -> tuple[np.ndarray, np.ndarray]:
    state_energy_ev = np.real(np.diag(h_ks_ha)) * HA2EV
    relative_energy_ev = state_energy_ev - chemical_potential_ha * HA2EV
    keep = relative_energy_ev <= STATE_CUTOFF_EV + 1.0e-9
    return keep, relative_energy_ev


def calculate_partial_spectrum(
    omega_real_ha: np.ndarray,
    omega_imag_ha: np.ndarray,
    sigma_ks_ha: np.ndarray,
    h_ks_ha: np.ndarray,
    vxc_ks_ha: np.ndarray,
    exx_ks_ha: np.ndarray,
    chemical_potential_ha: float,
    keep_states: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    spectrum_ev_inverse, diagnostics = calculate_causal_spectrum(
        omega_real_ha,
        omega_imag_ha,
        sigma_ks_ha,
        h_ks_ha,
        vxc_ks_ha,
        exx_ks_ha,
        chemical_potential_ha,
        keep_states,
        green_function_broadening_ev=GREEN_FUNCTION_BROADENING_EV,
    )
    return spectrum_ev_inverse, diagnostics


# The figure is generated at its final double-column width. The line widths
# are scaled from the previous 13.2-inch preview so their article-scale
# appearance stays unchanged while the text is corrected.
FIGSIZE = (6.9, 2.72)
DPI = 300
TARGET_LW = 1.8
PREDICTION_LW = 1.0
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
PREDICTION_COLOR = "#ff7f0e"
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 9.0


def draw_panel(
    axis: plt.Axes,
    energy_ev: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    panel_label: str,
    show_legend: bool,
) -> None:
    axis.plot(
        energy_ev,
        target,
        color=TARGET_COLOR,
        lw=TARGET_LW,
        alpha=TARGET_ALPHA,
        label="Target",
        zorder=2,
    )
    axis.plot(
        energy_ev,
        prediction,
        color=PREDICTION_COLOR,
        lw=PREDICTION_LW,
        label="Prediction",
        zorder=3,
    )
    axis.set_xlim(XMIN_EV, XMAX_EV)
    axis.set_ylim(bottom=0.0)
    axis.set_xticks([-40, -20, 0, 20])
    axis.tick_params(direction="out", labelsize=TICK_SIZE)
    axis.text(
        0.96,
        0.95,
        panel_label,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_SIZE,
    )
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
    source = np.load(SOURCE_PATH)
    omega_imag_all = source["omega_imag_ha"]
    chemical_potential_ha = float(source["chemical_potential_ha"])
    omega_real_ha = np.arange(
        XMIN_EV / HA2EV,
        XMAX_EV / HA2EV,
        ENERGY_STEP_EV / HA2EV,
    )
    energy_ev = (omega_real_ha - chemical_potential_ha) * HA2EV
    keep_states, relative_state_energy_ev = state_mask(
        source["h_ks_ha"],
        chemical_potential_ha,
    )

    original_pole_step_ev = continuation.POLE_STEP_EV
    continuation.POLE_STEP_EV = DELTA_E_EV

    try:
        apply_paper_style(
            **{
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
            }
        )

        figure, axes = plt.subplots(
            1,
            2,
            figsize=FIGSIZE,
            dpi=DPI,
            sharey=True,
        )
        report: dict[str, object] = {
            "source": str(SOURCE_PATH),
            "figure_size_inch": list(FIGSIZE),
            "dpi": DPI,
            "font_family": "serif / Computer Modern mathtext",
            "axis_label_size_pt": FONT_SIZE,
            "tick_label_size_pt": TICK_SIZE,
            "legend_size_pt": LEGEND_SIZE,
            "state_cutoff_eV_relative_to_chemical_potential": 20.0,
            "xlim_eV": [XMIN_EV, XMAX_EV],
            "target_linewidth_pt": TARGET_LW,
            "prediction_linewidth_pt": PREDICTION_LW,
            "target_alpha": TARGET_ALPHA,
            "shift_eV": SHIFT_EV,
            "broadening_ha": BROADENING_HA,
            "analytic_continuation": method_parameters(
                self_energy_broadening_ev=SELF_ENERGY_BROADENING_EV,
                green_function_broadening_ev=GREEN_FUNCTION_BROADENING_EV,
            ),
            "included_states_one_based": [
                int(index + 1) for index, keep in enumerate(keep_states) if keep
            ],
            "relative_state_energy_eV": [
                float(value) for value in relative_state_energy_ev
            ],
            "panels": {},
        }

        for axis, n_frequencies, panel_label, show_legend in zip(
            axes,
            (16, 32),
            ("(a)", "(b)"),
            (True, False),
        ):
            indices = select_frequency_indices(len(omega_imag_all), n_frequencies)
            spectra: dict[str, np.ndarray] = {}
            diagnostics: dict[str, object] = {}
            for label, source_key in (
                ("target", "sigma_target_ks_ha"),
                ("prediction", "sigma_prediction_ks_ha"),
            ):
                spectra[label], diagnostics[label] = calculate_partial_spectrum(
                    omega_real_ha,
                    omega_imag_all[indices],
                    source[source_key][indices],
                    source["h_ks_ha"],
                    source["vxc_ks_ha"],
                    source["exx_ks_ha"],
                    chemical_potential_ha,
                    keep_states,
                )
            draw_panel(
                axis,
                energy_ev,
                spectra["target"],
                spectra["prediction"],
                panel_label,
                show_legend,
            )
            report["panels"][str(n_frequencies)] = {
                "frequency_indices_zero_based": indices.tolist(),
                "target_max": float(np.max(spectra["target"])),
                "prediction_max": float(np.max(spectra["prediction"])),
                "mean_absolute_curve_difference_eV_inverse": float(
                    np.mean(np.abs(spectra["target"] - spectra["prediction"]))
                ),
                "causal_nnls_diagnostics": diagnostics,
            }

        axes[0].set_ylabel(r"$A(\omega-\mu)$ (eV$^{-1}$)", fontsize=FONT_SIZE)
        axes[1].tick_params(axis="y", left=False, labelleft=False)
        for axis in axes:
            axis.set_xlabel(r"$\omega-\mu$ (eV)", fontsize=FONT_SIZE)

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        figure.subplots_adjust(
            left=0.095,
            right=0.998,
            bottom=0.235,
            top=0.985,
            wspace=0.0,
        )
        output_stem = OUTPUT_ROOT / "fig03_h2o_partial_states_right35_xmin40_target1pt_joined_paper_font"
        figure.savefig(output_stem.with_suffix(".png"), dpi=DPI, bbox_inches=None)
        figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches=None)
        plt.close(figure)
        output_stem.with_suffix(".json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        print(output_stem.with_suffix(".png"))
        print(output_stem.with_suffix(".pdf"))
        print(output_stem.with_suffix(".json"))
    finally:
        continuation.POLE_STEP_EV = original_pole_step_ev


if __name__ == "__main__":
    main()

