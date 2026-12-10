from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FULL_SCAN_ROOT = Path(__file__).resolve().parent
SCAN_ROOT = FULL_SCAN_ROOT.parent
RAW_ROOT = Path(__file__).resolve().parents[3] / 'fig05_h2o_mix_structure04'
OUTPUT_ROOT = FULL_SCAN_ROOT / "results"
sys.path.insert(0, str(SCAN_ROOT))

from grid_scaled_continuation import calculate_causal_spectrum  # noqa: E402

scan_spec = importlib.util.spec_from_file_location(
    "representative_scan_inputs", SCAN_ROOT / "scan_fig05_regularization.py"
)
if scan_spec is None or scan_spec.loader is None:
    raise ImportError("Could not load the existing scan input loader")
scan_module = importlib.util.module_from_spec(scan_spec)
scan_spec.loader.exec_module(scan_module)

DELTA_E_VALUES = (1.0, 2.0, 4.0)
ALPHA_VALUES = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2)
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
RES_EV = 0.01
HA2EV = 27.21138602


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    systems = scan_module.load_systems()
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.5 * RES_EV, RES_EV)
    results: list[dict[str, object]] = []
    curves: dict[str, np.ndarray] = {"energy_ev": energy_ev}

    for system_name, system in systems.items():
        keep = np.asarray(system["keep"], dtype=bool)
        all_states = np.flatnonzero(keep)
        omega_real_ha = float(system["mu"]) + energy_ev / HA2EV
        print(f"{system_name}: using {len(all_states)} states", flush=True)
        for delta_e_ev in DELTA_E_VALUES:
            for alpha in ALPHA_VALUES:
                print(
                    f"  delta_E={delta_e_ev:g} eV alpha={alpha:.0e}",
                    flush=True,
                )
                entry: dict[str, object] = {
                    "system": system_name,
                    "delta_E_eV": delta_e_ev,
                    "smoothness_alpha": alpha,
                    "state_count": int(len(all_states)),
                    "state_indices_zero_based": all_states.tolist(),
                }
                for model in ("target", "prediction"):
                    spectrum, diagnostics = calculate_causal_spectrum(
                        omega_real_ha,
                        system["omega_imag"],
                        system[f"sigma_{model}"],
                        system["h"],
                        system["vxc"],
                        system["exx"],
                        float(system["mu"]),
                        keep,
                        delta_e_ev,
                        alpha,
                    )
                    fit_errors = np.asarray(
                        [item["weighted_matsubara_relative_l2"] for item in diagnostics],
                        dtype=float,
                    )
                    active = np.asarray(
                        [item["active_residue_count"] for item in diagnostics],
                        dtype=float,
                    )
                    roughness = np.asarray(
                        [item["scaled_residue_roughness"] for item in diagnostics],
                        dtype=float,
                    )
                    entry[f"{model}_mean_fit_error"] = float(np.mean(fit_errors))
                    entry[f"{model}_maximum_fit_error"] = float(np.max(fit_errors))
                    entry[f"{model}_mean_active_residues"] = float(np.mean(active))
                    entry[f"{model}_mean_roughness"] = float(np.mean(roughness))
                    entry[f"{model}_maximum_spectrum"] = float(np.max(spectrum))
                    entry[f"{model}_integrated_spectrum"] = float(
                        np.trapezoid(spectrum, energy_ev)
                    )
                    curves[
                        f"{system_name}_{model}_d{delta_e_ev:g}_a{alpha:.0e}"
                    ] = spectrum
                results.append(entry)

    report = {
        "source_root": str(RAW_ROOT),
        "state_selection": "all states in the original [-35, 35] eV window",
        "delta_E_values_eV": list(DELTA_E_VALUES),
        "smoothness_alpha_values": list(ALPHA_VALUES),
        "smoothness_operator": "D2 / delta_E^2 applied to the residue grid",
        "self_energy_broadening_gamma_eV": 0.5,
        "green_function_shift_eta_eV": 0.2,
        "energy_window_eV": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "resolution_eV": RES_EV,
        "results": results,
    }
    (OUTPUT_ROOT / "full_state_scan_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savez_compressed(OUTPUT_ROOT / "full_state_scan_spectra.npz", **curves)

    # Compare the full-state spectra for the two least-smoothing candidates.
    for system_name in systems:
        figure, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), dpi=180, sharex=True)
        for axis, model in zip(axes, ("target", "prediction")):
            for delta_e_ev in DELTA_E_VALUES:
                for alpha, linestyle in ((1.0e-4, "-"), (1.0e-3, "--")):
                    key = f"{system_name}_{model}_d{delta_e_ev:g}_a{alpha:.0e}"
                    axis.plot(
                        energy_ev,
                        curves[key],
                        lw=0.9,
                        linestyle=linestyle,
                        label=rf"$\Delta E={delta_e_ev:g}$, $\alpha={alpha:.0e}$",
                    )
            axis.set_ylim(bottom=0.0)
            axis.set_xlim(DISPLAY_MIN_EV, DISPLAY_MAX_EV)
            axis.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
            axis.set_title(f"{system_name} {model}, all retained states")
            axis.legend(fontsize=6, ncol=3)
        axes[-1].set_xlabel(r"$\omega-\mu$ (eV)")
        figure.tight_layout()
        figure.savefig(OUTPUT_ROOT / f"{system_name}_full_state_spectra.png", bbox_inches="tight")
        plt.close(figure)

    print(OUTPUT_ROOT / "full_state_scan_summary.json")
    print(OUTPUT_ROOT / "full_state_scan_spectra.npz")


if __name__ == "__main__":
    main()
