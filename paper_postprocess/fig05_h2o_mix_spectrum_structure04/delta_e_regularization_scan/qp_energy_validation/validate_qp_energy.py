from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


SCAN_ROOT = Path(__file__).resolve().parents[1]
SPECTRUM_ROOT = SCAN_ROOT.parent
SOURCE_ROOT = Path(__file__).resolve().parents[3] / 'fig05_h2o_mix_structure04'
OUTPUT_ROOT = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(SCAN_ROOT))
sys.path.insert(0, str(SOURCE_ROOT / "scripts"))

from grid_scaled_continuation import (  # noqa: E402
    HA2EV,
    SELF_ENERGY_BROADENING_EV,
    fit_nonnegative_residues,
    pole_grid,
)

import generate_fig05_variant as variant  # noqa: E402


DELTA_E_VALUES = (1.0, 2.0, 4.0)
ALPHA_VALUES = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2)
STATE_MIN_EV = -35.0
STATE_MAX_EV = 35.0
ROOT_SEARCH_HALF_WIDTH_EV = 100.0
ROOT_SEARCH_STEP_EV = 0.05


def parse_aims_qp(path: Path) -> tuple[float, np.ndarray]:
    """Read the final chemical potential and GW QP table from an AIMS log."""

    text = path.read_text(encoding="utf-8", errors="replace")
    mu_matches = re.findall(
        r"Chemical\s+potential\s*\(Fermi level\):\s*"
        r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s*eV",
        text,
        flags=re.IGNORECASE,
    )
    if not mu_matches:
        raise ValueError(f"No chemical potential found in {path}")

    start = text.rfind("GW quasi-particle energy levels")
    end = text.find("Valence band maximum (VBM) from the GW", start)
    if start < 0 or end < 0:
        raise ValueError(f"No complete GW QP table found in {path}")

    rows: list[tuple[int, float]] = []
    for line in text[start:end].splitlines():
        fields = line.split()
        if len(fields) != 7 or not fields[0].isdigit():
            continue
        try:
            rows.append((int(fields[0]), float(fields[-1])))
        except ValueError:
            continue
    if not rows or [row[0] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Unexpected QP state numbering in {path}")
    return float(mu_matches[-1]), np.asarray([row[1] for row in rows], dtype=float)


def load_systems() -> dict[str, dict[str, object]]:
    systems: dict[str, dict[str, object]] = {}

    n3_static = SOURCE_ROOT / "data" / "static" / "n3_structure_11"
    n3_matrices = SOURCE_ROOT / "data" / "matrices" / "n3_mixed73_source11"
    n3_mu_ha, _, n3_h, n3_exx, n3_vxc = variant.load_static(n3_static)
    n3_target = np.load(n3_matrices / "self_energy_ks_target.npy")
    n3_prediction = np.load(n3_matrices / "self_energy_ks_prediction.npy")
    n3_omega = np.load(n3_matrices / "omega_imag.npy")
    n3_keep = select_states(n3_h, n3_mu_ha)
    n3_mu_ev, n3_direct_qp_ev = parse_aims_qp(n3_static / "job.log")
    systems["n3"] = {
        "mu_ha": n3_mu_ha,
        "mu_ev": n3_mu_ev,
        "h": n3_h,
        "exx": n3_exx,
        "vxc": n3_vxc,
        "omega_imag_ha": n3_omega,
        "target": n3_target,
        "prediction": n3_prediction,
        "keep": n3_keep,
        "direct_qp_ev": n3_direct_qp_ev,
        "aims_log": str(n3_static / "job.log"),
    }

    n4_static = SOURCE_ROOT / "data" / "static" / "structure_4"
    n4_matrices = SOURCE_ROOT / "data" / "matrices" / "structure_4"
    n4_mu_ha, eigenvec, n4_h, n4_exx, n4_vxc = variant.load_static(n4_static)
    n4_target_nao = np.load(n4_matrices / "target_nao.npy")
    n4_prediction_nao = np.load(n4_matrices / "prediction_nao.npy")
    n4_target = np.asarray([variant.get_ks_matrix(eigenvec, m) for m in n4_target_nao])
    n4_prediction = np.asarray(
        [variant.get_ks_matrix(eigenvec, m) for m in n4_prediction_nao]
    )
    n4_omega = variant.read_self_energy_binary(str(n4_static / "self_energy_grid.dat"))
    n4_keep = select_states(n4_h, n4_mu_ha)
    n4_mu_ev, n4_direct_qp_ev = parse_aims_qp(n4_static / "job.log")
    systems["n4"] = {
        "mu_ha": n4_mu_ha,
        "mu_ev": n4_mu_ev,
        "h": n4_h,
        "exx": n4_exx,
        "vxc": n4_vxc,
        "omega_imag_ha": n4_omega,
        "target": n4_target,
        "prediction": n4_prediction,
        "keep": n4_keep,
        "direct_qp_ev": n4_direct_qp_ev,
        "aims_log": str(n4_static / "job.log"),
    }
    return systems


def select_states(h_ks: np.ndarray, mu_ha: float) -> np.ndarray:
    energy_ev = (np.real(np.diag(h_ks)) - mu_ha) * HA2EV
    return (energy_ev >= STATE_MIN_EV) & (energy_ev <= STATE_MAX_EV)


def qpe_function(
    relative_energy_ev: float,
    residues: np.ndarray,
    poles_ev: np.ndarray,
    mu_ha: float,
    h_ha: complex,
    vxc_ha: complex,
    exx_ha: complex,
) -> float:
    kernel = 1.0 / (
        relative_energy_ev + 1j * SELF_ENERGY_BROADENING_EV - poles_ev
    )
    sigma_ha = (kernel @ residues) / HA2EV
    omega_ha = mu_ha + relative_energy_ev / HA2EV
    return float(
        np.real(omega_ha + vxc_ha - sigma_ha - h_ha - exx_ha)
    )


def solve_qpe_near_ks(
    ks_relative_ev: float,
    residues: np.ndarray,
    poles_ev: np.ndarray,
    mu_ha: float,
    h_ha: complex,
    vxc_ha: complex,
    exx_ha: complex,
) -> float:
    lower = ks_relative_ev - ROOT_SEARCH_HALF_WIDTH_EV
    upper = ks_relative_ev + ROOT_SEARCH_HALF_WIDTH_EV
    grid = np.arange(lower, upper + ROOT_SEARCH_STEP_EV * 0.5, ROOT_SEARCH_STEP_EV)
    values = np.asarray(
        [qpe_function(x, residues, poles_ev, mu_ha, h_ha, vxc_ha, exx_ha) for x in grid]
    )
    roots: list[float] = []
    for left, right, f_left, f_right in zip(
        grid[:-1], grid[1:], values[:-1], values[1:]
    ):
        if f_left == 0.0:
            roots.append(float(left))
        elif f_left * f_right < 0.0:
            roots.append(
                float(
                    brentq(
                        lambda x: qpe_function(
                            x, residues, poles_ev, mu_ha, h_ha, vxc_ha, exx_ha
                        ),
                        left,
                        right,
                        xtol=1.0e-10,
                    )
                )
            )
    if not roots:
        return float("nan")
    return min(roots, key=lambda root: abs(root - ks_relative_ev))


def continue_qp_energies(
    system: dict[str, object], model: str, delta_e_ev: float, alpha: float
) -> np.ndarray:
    h = np.asarray(system["h"])
    vxc = np.asarray(system["vxc"])
    exx = np.asarray(system["exx"])
    mu_ha = float(system["mu_ha"])
    omega_imag_ev = np.asarray(system["omega_imag_ha"]) * HA2EV
    sigma = np.asarray(system[model])
    keep = np.asarray(system["keep"], dtype=bool)
    poles_ev = pole_grid(delta_e_ev)
    qp = np.full(h.shape[0], np.nan, dtype=float)
    for state in np.flatnonzero(keep):
        residues, _ = fit_nonnegative_residues(
            omega_imag_ev,
            sigma[:, state, state] * HA2EV,
            delta_e_ev,
            alpha,
            poles_ev,
        )
        ks_relative_ev = float(np.real(h[state, state] - mu_ha) * HA2EV)
        qp[state] = solve_qpe_near_ks(
            ks_relative_ev,
            residues,
            poles_ev,
            mu_ha,
            h[state, state],
            vxc[state, state],
            exx[state, state],
        )
    return qp


def summarize(
    direct_relative_ev: np.ndarray,
    continued_relative_ev: np.ndarray,
    keep: np.ndarray,
) -> dict[str, float | int | None]:
    indices = np.flatnonzero(keep)
    direct = direct_relative_ev[indices]
    continued = continued_relative_ev[indices]
    valid = np.isfinite(continued) & np.isfinite(direct)
    if not np.any(valid):
        return {"state_count": int(len(indices)), "valid_state_count": 0}
    error = continued[valid] - direct[valid]
    occupied = valid & (direct < 0.0)
    unoccupied = valid & (direct >= 0.0)
    result: dict[str, float | int | None] = {
        "state_count": int(len(indices)),
        "valid_state_count": int(np.count_nonzero(valid)),
        "mae_eV": float(np.mean(np.abs(error))),
        "rmse_eV": float(np.sqrt(np.mean(error**2))),
        "max_abs_error_eV": float(np.max(np.abs(error))),
        "signed_bias_eV": float(np.mean(error)),
        "homo_abs_error_eV": None,
        "lumo_abs_error_eV": None,
    }
    if np.any(occupied):
        homo_idx = indices[np.flatnonzero(occupied)[np.argmax(direct[occupied])]]
        result["homo_abs_error_eV"] = float(
            abs(continued_relative_ev[homo_idx] - direct_relative_ev[homo_idx])
        )
    if np.any(unoccupied):
        lumo_idx = indices[np.flatnonzero(unoccupied)[np.argmin(direct[unoccupied])]]
        result["lumo_abs_error_eV"] = float(
            abs(continued_relative_ev[lumo_idx] - direct_relative_ev[lumo_idx])
        )
    return result


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    systems = load_systems()
    results: list[dict[str, object]] = []
    curves: dict[str, np.ndarray] = {}

    for system_name, system in systems.items():
        direct_relative_ev = np.asarray(system["direct_qp_ev"]) - float(system["mu_ev"])
        keep = np.asarray(system["keep"], dtype=bool)
        for delta_e_ev in DELTA_E_VALUES:
            for alpha in ALPHA_VALUES:
                row: dict[str, object] = {
                    "system": system_name,
                    "delta_E_eV": delta_e_ev,
                    "smoothness_alpha": alpha,
                    "aims_log": system["aims_log"],
                    "retained_state_indices_zero_based": np.flatnonzero(keep).tolist(),
                }
                for model in ("target", "prediction"):
                    continued_relative_ev = continue_qp_energies(
                        system, model, delta_e_ev, alpha
                    )
                    curves[
                        f"{system_name}_{model}_d{delta_e_ev:g}_a{alpha:.0e}"
                    ] = continued_relative_ev
                    row[model] = summarize(
                        direct_relative_ev, continued_relative_ev, keep
                    )
                results.append(row)

    report = {
        "purpose": "Select Delta E and alpha using QP-energy error against direct FHI-aims GW levels",
        "reference": "FHI-aims GW quasi-particle energy table in each local job.log",
        "energy_reference": "relative to the final AIMS chemical potential",
        "state_selection": f"KS states in [{STATE_MIN_EV}, {STATE_MAX_EV}] eV relative to mu",
        "delta_E_values_eV": list(DELTA_E_VALUES),
        "smoothness_alpha_values": list(ALPHA_VALUES),
        "self_energy_broadening_gamma_eV": SELF_ENERGY_BROADENING_EV,
        "results": results,
    }
    (OUTPUT_ROOT / "qp_energy_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        OUTPUT_ROOT / "qp_energy_validation_curves.npz",
        **curves,
        n3_direct_relative_ev=np.asarray(systems["n3"]["direct_qp_ev"])
        - float(systems["n3"]["mu_ev"]),
        n4_direct_relative_ev=np.asarray(systems["n4"]["direct_qp_ev"])
        - float(systems["n4"]["mu_ev"]),
    )
    for system_name in systems:
        print(f"\n{system_name}")
        for row in results:
            if row["system"] != system_name:
                continue
            target = row["target"]
            prediction = row["prediction"]
            print(
                "d={delta_E_eV:g} a={smoothness_alpha:.0e} "
                "target MAE={t[mae_eV]:.5f} eV pred MAE={p[mae_eV]:.5f} eV "
                "target HOMO/LUMO={t[homo_abs_error_eV]}/{t[lumo_abs_error_eV]} "
                "pred HOMO/LUMO={p[homo_abs_error_eV]}/{p[lumo_abs_error_eV]}".format(
                    delta_E_eV=row["delta_E_eV"],
                    smoothness_alpha=row["smoothness_alpha"],
                    t=target,
                    p=prediction,
                )
            )
    print(OUTPUT_ROOT / "qp_energy_validation.json")


if __name__ == "__main__":
    main()
