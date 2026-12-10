from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve()
FIGURE_ROOT = HERE.parent.parent
DATA_ROOT = FIGURE_ROOT / "data"
OUTPUT_ROOT = FIGURE_ROOT / "output" / "delta_e_convergence"
COMMON_ROOT = FIGURE_ROOT.parent / "common"
sys.path.insert(0, str(COMMON_ROOT))

import causal_spectral_continuation as csc  # noqa: E402


HA2EV = 27.21138602
SOURCE_PATH = DATA_ROOT / "h2o_fig3_source_data.npz"
XMIN_EV = -40.0
XMAX_EV = 35.0
ENERGY_STEP_EV = 0.01
STATE_CUTOFF_EV = 20.0
SELF_ENERGY_GAMMA_EV = 0.5
GREEN_FUNCTION_ETA_EV = 0.2
DELTA_E_VALUES = (4.0, 2.0, 1.0)


def state_mask(h_ks_ha: np.ndarray, mu_ha: float) -> np.ndarray:
    relative_energy_ev = np.real(np.diag(h_ks_ha)) * HA2EV - mu_ha * HA2EV
    return relative_energy_ev <= STATE_CUTOFF_EV + 1.0e-9


def calculate_for_delta_e(
    source: np.lib.npyio.NpzFile,
    delta_e_ev: float,
    omega_real_ha: np.ndarray,
    keep_states: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    original_step = csc.POLE_STEP_EV
    csc.POLE_STEP_EV = float(delta_e_ev)
    try:
        return csc.calculate_causal_spectrum(
            omega_real_ha,
            source["omega_imag_ha"],
            source["sigma_target_ks_ha"],
            source["h_ks_ha"],
            source["vxc_ks_ha"],
            source["exx_ks_ha"],
            float(source["chemical_potential_ha"]),
            keep_states,
            self_energy_broadening_ev=SELF_ENERGY_GAMMA_EV,
            green_function_broadening_ev=GREEN_FUNCTION_ETA_EV,
        )
    finally:
        csc.POLE_STEP_EV = original_step


def main() -> None:
    source = np.load(SOURCE_PATH)
    mu_ha = float(source["chemical_potential_ha"])
    omega_real_ha = np.arange(
        XMIN_EV / HA2EV,
        XMAX_EV / HA2EV + 0.5 * ENERGY_STEP_EV / HA2EV,
        ENERGY_STEP_EV / HA2EV,
    )
    energy_ev = omega_real_ha * HA2EV
    keep_states = state_mask(source["h_ks_ha"], mu_ha)

    spectra: dict[str, np.ndarray] = {}
    diagnostics: dict[str, object] = {}
    for delta_e_ev in DELTA_E_VALUES:
        spectrum, diag = calculate_for_delta_e(
            source, delta_e_ev, omega_real_ha, keep_states
        )
        key = f"{delta_e_ev:g}"
        spectra[key] = spectrum
        diagnostics[key] = {
            "delta_E_eV": delta_e_ev,
            "pole_count": int(len(np.arange(csc.SUPPORT_MIN_EV, csc.SUPPORT_MAX_EV + 0.5 * delta_e_ev, delta_e_ev))),
            "max_spectrum_eV_inverse": float(np.max(spectrum)),
            "integrated_spectrum": float(np.trapezoid(spectrum, energy_ev)),
            "nnls_diagnostics": diag,
        }

    reference = spectra["1"]
    for key, spectrum in spectra.items():
        diagnostics[key]["mean_absolute_difference_vs_1eV"] = float(
            np.mean(np.abs(spectrum - reference))
        )
        diagnostics[key]["maximum_absolute_difference_vs_1eV"] = float(
            np.max(np.abs(spectrum - reference))
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_ROOT / "fig03_delta_e_convergence_spectra.npz",
        energy_ev=energy_ev,
        **{f"spectrum_delta_e_{key}_ev_inverse": value for key, value in spectra.items()},
    )
    report = {
        "source": str(SOURCE_PATH),
        "delta_E_values_eV": list(DELTA_E_VALUES),
        "self_energy_broadening_gamma_eV": SELF_ENERGY_GAMMA_EV,
        "green_function_shift_eta_eV": GREEN_FUNCTION_ETA_EV,
        "state_cutoff_eV": STATE_CUTOFF_EV,
        "included_state_count": int(np.count_nonzero(keep_states)),
        "energy_window_eV": [XMIN_EV, XMAX_EV],
        "results": diagnostics,
    }
    (OUTPUT_ROOT / "fig03_delta_e_convergence.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(6.9, 3.2), dpi=200)
    for key in ("4", "2", "1"):
        plt.plot(energy_ev, spectra[key], label=rf"$\Delta E={key}\,\mathrm{{eV}}$", lw=1.2)
    plt.xlim(XMIN_EV, XMAX_EV)
    plt.ylim(bottom=0.0)
    plt.xlabel(r"$\omega$ (eV)")
    plt.ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_ROOT / "fig03_delta_e_convergence.png", bbox_inches="tight")
    plt.savefig(OUTPUT_ROOT / "fig03_delta_e_convergence.pdf", bbox_inches="tight")
    plt.close()
    print(OUTPUT_ROOT / "fig03_delta_e_convergence.png")
    print(OUTPUT_ROOT / "fig03_delta_e_convergence.json")


if __name__ == "__main__":
    main()
