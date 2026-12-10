from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCAN_ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = SCAN_ROOT.parent
RAW_ROOT = Path(__file__).resolve().parents[2] / 'fig05_h2o_mix_structure04'
OUTPUT_ROOT = SCAN_ROOT / "results"
sys.path.insert(0, str(SCAN_ROOT))
from grid_scaled_continuation import calculate_causal_spectrum  # noqa: E402


VARIANT_SCRIPT = RAW_ROOT / "scripts" / "generate_fig05_variant.py"
variant_spec = importlib.util.spec_from_file_location("fig05_raw_variant_scan", VARIANT_SCRIPT)
if variant_spec is None or variant_spec.loader is None:
    raise ImportError(f"Cannot load {VARIANT_SCRIPT}")
variant = importlib.util.module_from_spec(variant_spec)
variant_spec.loader.exec_module(variant)

DELTA_E_VALUES = (1.0, 2.0, 4.0)
ALPHA_VALUES = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2)
DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
RES_EV = 0.05
HA2EV = 27.21138602


def load_systems() -> dict[str, dict[str, object]]:
    systems: dict[str, dict[str, object]] = {}
    n3_matrices = RAW_ROOT / "data" / "matrices" / "n3_mixed73_source11"
    n3_static = RAW_ROOT / "data" / "static" / "n3_structure_11"
    n3_target = np.load(n3_matrices / "self_energy_ks_target.npy")
    n3_prediction = np.load(n3_matrices / "self_energy_ks_prediction.npy")
    n3_omega_imag = np.load(n3_matrices / "omega_imag.npy")
    n3_mu, _, n3_h, n3_exx, n3_vxc = variant.load_static(n3_static)
    n3_keep, n3_energies = variant.select_valence_states(n3_h, n3_mu)
    systems["n3"] = {
        "sigma_target": n3_target,
        "sigma_prediction": n3_prediction,
        "omega_imag": n3_omega_imag,
        "mu": n3_mu,
        "h": n3_h,
        "exx": n3_exx,
        "vxc": n3_vxc,
        "keep": n3_keep,
        "energies": n3_energies,
    }

    n4_matrices = RAW_ROOT / "data" / "matrices" / "structure_4"
    n4_static = RAW_ROOT / "data" / "static" / "structure_4"
    n4_target_nao = np.load(n4_matrices / "target_nao.npy")
    n4_prediction_nao = np.load(n4_matrices / "prediction_nao.npy")
    n4_mu, eigenvec, n4_h, n4_exx, n4_vxc = variant.load_static(n4_static)
    n4_target = np.asarray([variant.get_ks_matrix(eigenvec, matrix) for matrix in n4_target_nao])
    n4_prediction = np.asarray([variant.get_ks_matrix(eigenvec, matrix) for matrix in n4_prediction_nao])
    n4_omega_imag = variant.read_self_energy_binary(str(n4_static / "self_energy_grid.dat"))
    n4_keep, n4_energies = variant.select_valence_states(n4_h, n4_mu)
    systems["n4"] = {
        "sigma_target": n4_target,
        "sigma_prediction": n4_prediction,
        "omega_imag": n4_omega_imag,
        "mu": n4_mu,
        "h": n4_h,
        "exx": n4_exx,
        "vxc": n4_vxc,
        "keep": n4_keep,
        "energies": n4_energies,
    }
    return systems


def representative_states(keep: np.ndarray) -> np.ndarray:
    indices = np.flatnonzero(keep)
    picks = np.unique([indices[0], indices[len(indices) // 2], indices[-1]])
    return picks.astype(int)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    systems = load_systems()
    energy_ev = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.5 * RES_EV, RES_EV)
    results: list[dict[str, object]] = []
    curves: dict[str, np.ndarray] = {"energy_ev": energy_ev}

    for system_name, system in systems.items():
        keep = system["keep"]
        states = representative_states(keep)
        omega_real_ha = float(system["mu"]) + energy_ev / HA2EV
        for delta_e_ev in DELTA_E_VALUES:
            for alpha in ALPHA_VALUES:
                entry: dict[str, object] = {
                    "system": system_name,
                    "delta_E_eV": delta_e_ev,
                    "smoothness_alpha": alpha,
                    "state_indices_zero_based": states.tolist(),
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
                        state_indices=states,
                    )
                    entry[f"{model}_mean_fit_error"] = float(
                        np.mean([item["weighted_matsubara_relative_l2"] for item in diagnostics])
                    )
                    entry[f"{model}_mean_active_residues"] = float(
                        np.mean([item["active_residue_count"] for item in diagnostics])
                    )
                    entry[f"{model}_mean_roughness"] = float(
                        np.mean([item["scaled_residue_roughness"] for item in diagnostics])
                    )
                    curves[f"{system_name}_{model}_d{delta_e_ev:g}_a{alpha:.0e}"] = spectrum
                results.append(entry)

    report = {
        "source_root": str(RAW_ROOT),
        "delta_E_values_eV": list(DELTA_E_VALUES),
        "smoothness_alpha_values": list(ALPHA_VALUES),
        "smoothness_operator": "D2 / delta_E^2 applied to the residue grid",
        "self_energy_broadening_gamma_eV": 0.5,
        "green_function_shift_eta_eV": 0.2,
        "energy_window_eV": [DISPLAY_MIN_EV, DISPLAY_MAX_EV],
        "resolution_eV": RES_EV,
        "results": results,
    }
    (OUTPUT_ROOT / "scan_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT_ROOT / "scan_spectra.npz", **curves)

    for system_name in systems:
        figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=180)
        rows = [row for row in results if row["system"] == system_name]
        for delta_e_ev in DELTA_E_VALUES:
            selected = [row for row in rows if row["delta_E_eV"] == delta_e_ev]
            axes[0].plot(
                [row["target_mean_fit_error"] for row in selected],
                [row["target_mean_roughness"] for row in selected],
                marker="o",
                label=rf"$\Delta E={delta_e_ev:g}$ eV",
            )
            axes[1].plot(
                [row["smoothness_alpha"] for row in selected],
                [row["target_mean_fit_error"] for row in selected],
                marker="o",
                label=rf"$\Delta E={delta_e_ev:g}$ eV",
            )
        axes[0].set_xlabel("Matsubara fit error")
        axes[0].set_ylabel("Scaled residue roughness")
        axes[1].set_xscale("log")
        axes[1].set_xlabel(r"Smoothness $\alpha$")
        axes[1].set_ylabel("Matsubara fit error")
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(OUTPUT_ROOT / f"{system_name}_alpha_scan.png", bbox_inches="tight")
        plt.close(figure)

    print(OUTPUT_ROOT / "scan_summary.json")
    print(OUTPUT_ROOT / "scan_spectra.npz")


if __name__ == "__main__":
    main()
