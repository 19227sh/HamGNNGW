"""Grid-aware causal continuation used only by the parameter scan."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


HA2EV = 27.21138602
SUPPORT_MIN_EV = -500.0
SUPPORT_MAX_EV = 800.0
SMOOTHNESS_ALPHA = 1.0e-4
REAL_WEIGHT = 1.0
IMAG_WEIGHT = 0.5
SELF_ENERGY_BROADENING_EV = 0.5
GREEN_FUNCTION_BROADENING_EV = 0.2


def pole_grid(delta_e_ev: float) -> np.ndarray:
    count = int(round((SUPPORT_MAX_EV - SUPPORT_MIN_EV) / delta_e_ev)) + 1
    return np.linspace(SUPPORT_MIN_EV, SUPPORT_MAX_EV, count)


def second_difference_scaled(n_values: int, delta_e_ev: float) -> np.ndarray:
    return np.diff(np.eye(n_values), n=2, axis=0) / (delta_e_ev**2)


def fit_nonnegative_residues(
    omega_imag_ev: np.ndarray,
    sigma_iw_ev: np.ndarray,
    delta_e_ev: float,
    smoothness_alpha: float,
    poles_ev: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | int]]:
    omega = np.asarray(omega_imag_ev, dtype=float)
    sigma = np.asarray(sigma_iw_ev, dtype=np.complex128)
    kernel = 1.0 / (1j * omega[:, None] - poles_ev[None, :])
    difference = second_difference_scaled(len(poles_ev), delta_e_ev)
    matrix = np.vstack(
        [
            REAL_WEIGHT * kernel.real,
            IMAG_WEIGHT * kernel.imag,
            np.sqrt(smoothness_alpha) * difference,
        ]
    )
    vector = np.concatenate(
        [
            REAL_WEIGHT * sigma.real,
            IMAG_WEIGHT * sigma.imag,
            np.zeros(difference.shape[0]),
        ]
    )
    residues, residual_norm = nnls(matrix, vector, maxiter=10000)
    fitted = kernel @ residues
    weighted_signal = np.concatenate([REAL_WEIGHT * sigma.real, IMAG_WEIGHT * sigma.imag])
    weighted_error = np.concatenate(
        [REAL_WEIGHT * (fitted - sigma).real, IMAG_WEIGHT * (fitted - sigma).imag]
    )
    relative_error = float(
        np.linalg.norm(weighted_error) / max(np.linalg.norm(weighted_signal), 1.0e-30)
    )
    roughness = float(np.linalg.norm(difference @ residues))
    return residues, {
        "nnls_residual_norm": float(residual_norm),
        "weighted_matsubara_relative_l2": relative_error,
        "active_residue_count": int(np.count_nonzero(residues > 1.0e-12)),
        "residue_sum_eV2": float(np.sum(residues)),
        "scaled_residue_roughness": roughness,
    }


def calculate_causal_spectrum(
    omega_real_ha: np.ndarray,
    omega_imag_ha: np.ndarray,
    sigma_ks_ha: np.ndarray,
    h_ks_ha: np.ndarray,
    vxc_ks_ha: np.ndarray,
    exx_ks_ha: np.ndarray,
    chemical_potential_ha: float,
    keep_states: np.ndarray,
    delta_e_ev: float,
    smoothness_alpha: float,
    state_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    omega_real = np.asarray(omega_real_ha, dtype=float)
    omega_imag_ev = np.asarray(omega_imag_ha, dtype=float) * HA2EV
    sigma = np.asarray(sigma_ks_ha, dtype=np.complex128)
    keep = np.asarray(keep_states, dtype=bool)
    poles_ev = pole_grid(delta_e_ev)
    relative_energy_ev = (omega_real - chemical_potential_ha) * HA2EV
    real_axis_kernel = 1.0 / (
        relative_energy_ev[:, None] + 1j * SELF_ENERGY_BROADENING_EV - poles_ev[None, :]
    )
    total_spectrum = np.zeros(len(omega_real), dtype=float)
    diagnostics: list[dict[str, float | int]] = []
    if state_indices is None:
        states = np.flatnonzero(keep)
    else:
        states = np.asarray(state_indices, dtype=int)
        states = states[keep[states]]

    for state in states:
        residues, fit_diagnostic = fit_nonnegative_residues(
            omega_imag_ev,
            sigma[:, state, state] * HA2EV,
            delta_e_ev,
            smoothness_alpha,
            poles_ev,
        )
        sigma_real_ha = (real_axis_kernel @ residues) / HA2EV
        inverse_green_ha = (
            omega_real
            + vxc_ks_ha[state, state]
            + 1j * GREEN_FUNCTION_BROADENING_EV / HA2EV
            - sigma_real_ha
            - h_ks_ha[state, state]
            - exx_ks_ha[state, state]
        )
        state_spectrum = -np.imag(1.0 / inverse_green_ha) / (np.pi * HA2EV)
        total_spectrum += state_spectrum
        diagnostics.append({"state_one_based": int(state + 1), **fit_diagnostic})

    return total_spectrum, diagnostics
