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
sys.path.insert(0, str(SCRIPT_ROOT))

from plot_fig03_paper_font import (  # noqa: E402
    ENERGY_STEP_EV,
    HA2EV,
    SOURCE_PATH,
    SHIFT_EV,
    GREEN_FUNCTION_BROADENING_EV,
    SELF_ENERGY_BROADENING_EV,
    XMAX_EV,
    XMIN_EV,
    calculate_partial_spectrum,
    method_parameters,
    select_frequency_indices,
    state_mask,
)


OUTPUT_ROOT = FIGURE_ROOT / "final"
OUTPUT_STEM = OUTPUT_ROOT / "fig03_h2o_spectra"

FIGSIZE = (8.0, 6.0)
DPI = 220
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
REFERENCE_TARGET_LINEWIDTH_PT = 3.5
PREDICTION_COLOR = "#ff7f0e"
REFERENCE_PREDICTION_LINEWIDTH_PT = 2.0
TARGET_LINEWIDTH = REFERENCE_TARGET_LINEWIDTH_PT
PREDICTION_LINEWIDTH = REFERENCE_PREDICTION_LINEWIDTH_PT


def main() -> None:
    source = np.load(SOURCE_PATH)
    omega_imag_all = source["omega_imag_ha"]
    selected_indices = select_frequency_indices(len(omega_imag_all), 32)
    chemical_potential_ha = float(source["chemical_potential_ha"])
    omega_real_ha = np.arange(
        XMIN_EV / HA2EV,
        XMAX_EV / HA2EV,
        ENERGY_STEP_EV / HA2EV,
    )
    energy_ev = (omega_real_ha - chemical_potential_ha) * HA2EV
    keep_states, _ = state_mask(
        source["h_ks_ha"],
        chemical_potential_ha,
    )

    spectra: dict[str, np.ndarray] = {}
    for label, source_key in (
        ("target", "sigma_target_ks_ha"),
        ("prediction", "sigma_prediction_ks_ha"),
    ):
        spectra[label], _ = calculate_partial_spectrum(
            omega_real_ha,
            omega_imag_all[selected_indices],
            source[source_key][selected_indices],
            source["h_ks_ha"],
            source["vxc_ks_ha"],
            source["exx_ks_ha"],
            chemical_potential_ha,
            keep_states,
        )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 18,
            "axes.labelsize": 22,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 16,
            "axes.linewidth": 1.5,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axis = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    axis.plot(
        energy_ev,
        spectra["target"],
        color=TARGET_COLOR,
        alpha=TARGET_ALPHA,
        linewidth=TARGET_LINEWIDTH,
        label="Target",
    )
    axis.plot(
        energy_ev,
        spectra["prediction"],
        color=PREDICTION_COLOR,
        linewidth=PREDICTION_LINEWIDTH,
        label="Prediction",
    )
    axis.set_xlabel(r"$\omega-\mu$ (eV)")
    axis.set_ylabel(r"$A(\omega-\mu)$ (eV$^{-1}$)")
    axis.set_xlim(XMIN_EV, XMAX_EV)
    visible = (energy_ev >= XMIN_EV) & (energy_ev <= XMAX_EV)
    visible_max = max(
        float(np.max(spectra["target"][visible])),
        float(np.max(spectra["prediction"][visible])),
    )
    axis.set_ylim(0.0, 1.10 * visible_max)
    axis.set_xticks([-40, -20, 0, 20])
    axis.legend(loc="upper left", frameon=True, handlelength=2.3)
    axis.tick_params(direction="out")
    figure.tight_layout(pad=0.8)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    figure.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=DPI)
    plt.close(figure)
    report = {
        "source": str(SOURCE_PATH),
        "analytic_continuation": method_parameters(
            self_energy_broadening_ev=SELF_ENERGY_BROADENING_EV,
            green_function_broadening_ev=GREEN_FUNCTION_BROADENING_EV,
        ),
        "shift_eV": SHIFT_EV,
        "xlim_eV": [XMIN_EV, XMAX_EV],
        "energy_step_eV": ENERGY_STEP_EV,
        "frequency_count": int(len(selected_indices)),
        "retained_state_count": int(np.count_nonzero(keep_states)),
        "target_linewidth_pt": REFERENCE_TARGET_LINEWIDTH_PT,
        "prediction_linewidth_pt": REFERENCE_PREDICTION_LINEWIDTH_PT,
        "target_alpha": TARGET_ALPHA,
        "target_max_eV_inverse": float(np.max(spectra["target"])),
        "prediction_max_eV_inverse": float(np.max(spectra["prediction"])),
    }
    (OUTPUT_ROOT / "fig03_causal_continuation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(OUTPUT_STEM.with_suffix(".pdf"), flush=True)


if __name__ == "__main__":
    main()
