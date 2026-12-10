"""Causal nonnegative spectral continuation for diagonal KS self-energies."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


HA2EV = 27.21138602
SUPPORT_MIN_EV = -500.0
SUPPORT_MAX_EV = 800.0
POLE_STEP_EV = 1.0
SMOOTHNESS_ALPHA = 1.0e-4
REAL_WEIGHT = 1.0
IMAG_WEIGHT = 0.5
SELF_ENERGY_BROADENING_EV = 0.5
GREEN_FUNCTION_BROADENING_EV = 0.5


def pole_grid() -> np.ndarray:
    """Return the fixed real-axis spectral support from the method report."""
    count = int(round((SUPPORT_MAX_EV - SUPPORT_MIN_EV) / POLE_STEP_EV)) + 1
    return np.linspace(SUPPORT_MIN_EV, SUPPORT_MAX_EV, count)


def second_difference(n_values: int) -> np.ndarray:
    return np.diff(np.eye(n_values), n=2, axis=0)


def fit_nonnegative_residues(
    omega_imag_ev: np.ndarray,
    sigma_iw_ev: np.ndarray,
    poles_ev: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit one KS diagonal element using weighted, smoothed NNLS."""
    poles = pole_grid() if poles_ev is None else np.asarray(poles_ev, dtype=float)
    omega = np.asarray(omega_imag_ev, dtype=float)
    sigma = np.asarray(sigma_iw_ev, dtype=np.complex128)
    if sigma.shape != omega.shape:
        raise ValueError(f"Matsubara data shape mismatch: {sigma.shape} vs {omega.shape}")

    kernel = 1.0 / (1j * omega[:, None] - poles[None, :])
    difference = second_difference(len(poles))
    matrix = np.vstack(
        [
            REAL_WEIGHT * kernel.real,
            IMAG_WEIGHT * kernel.imag,
            np.sqrt(SMOOTHNESS_ALPHA) * difference,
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
    return residues, {
        "nnls_residual_norm": float(residual_norm),
        "weighted_matsubara_relative_l2": relative_error,
        "active_residue_count": int(np.count_nonzero(residues > 1.0e-12)),
        "residue_sum_eV2": float(np.sum(residues)),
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
    *,
    self_energy_broadening_ev: float | None = None,
    green_function_broadening_ev: float | None = None,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    """Continue each retained KS diagonal and sum its retarded spectrum."""
    omega_real = np.asarray(omega_real_ha, dtype=float)
    omega_imag_ev = np.asarray(omega_imag_ha, dtype=float) * HA2EV
    sigma = np.asarray(sigma_ks_ha, dtype=np.complex128)
    if sigma.ndim != 3 or sigma.shape[0] != len(omega_imag_ev):
        raise ValueError("Expected sigma_ks_ha with shape (n_frequency, n_state, n_state)")
    if sigma.shape[1:] != np.asarray(h_ks_ha).shape:
        raise ValueError("Self-energy and KS Hamiltonian dimensions do not match")
    keep = np.asarray(keep_states, dtype=bool)
    if keep.shape != (sigma.shape[1],):
        raise ValueError("keep_states must contain one value per KS state")

    gamma_ev = (
        SELF_ENERGY_BROADENING_EV
        if self_energy_broadening_ev is None
        else float(self_energy_broadening_ev)
    )
    eta_ev = (
        GREEN_FUNCTION_BROADENING_EV
        if green_function_broadening_ev is None
        else float(green_function_broadening_ev)
    )
    if gamma_ev <= 0.0 or eta_ev <= 0.0:
        raise ValueError("Real-axis broadenings must be positive")

    poles_ev = pole_grid()
    relative_energy_ev = (omega_real - chemical_potential_ha) * HA2EV
    real_axis_kernel = 1.0 / (
        relative_energy_ev[:, None]
        + 1j * gamma_ev
        - poles_ev[None, :]
    )
    total_spectrum = np.zeros(len(omega_real), dtype=float)
    diagnostics: list[dict[str, float | int]] = []

    for state in np.flatnonzero(keep):
        sigma_iw_ev = sigma[:, state, state] * HA2EV
        residues, fit_diagnostic = fit_nonnegative_residues(
            omega_imag_ev, sigma_iw_ev, poles_ev
        )
        sigma_real_ha = (real_axis_kernel @ residues) / HA2EV
        inverse_green_ha = (
            omega_real
            + vxc_ks_ha[state, state]
            + 1j * eta_ev / HA2EV
            - sigma_real_ha
            - h_ks_ha[state, state]
            - exx_ks_ha[state, state]
        )
        green = 1.0 / inverse_green_ha
        state_spectrum = -np.imag(green) / (np.pi * HA2EV)
        total_spectrum += state_spectrum
        diagnostics.append(
            {
                "state_one_based": int(state + 1),
                **fit_diagnostic,
                "maximum_im_sigma_retarded_eV": float(
                    np.max((real_axis_kernel @ residues).imag)
                ),
                "spectrum_min_eV_inverse": float(np.min(state_spectrum)),
            }
        )

    return total_spectrum, diagnostics


def method_parameters(
    *,
    self_energy_broadening_ev: float | None = None,
    green_function_broadening_ev: float | None = None,
) -> dict[str, object]:
    gamma_ev = (
        SELF_ENERGY_BROADENING_EV
        if self_energy_broadening_ev is None
        else float(self_energy_broadening_ev)
    )
    eta_ev = (
        GREEN_FUNCTION_BROADENING_EV
        if green_function_broadening_ev is None
        else float(green_function_broadening_ev)
    )
    return {
        "model": "Sigma(z) = sum_j R_j / (z - E_j), R_j >= 0",
        "support_eV": [SUPPORT_MIN_EV, SUPPORT_MAX_EV],
        "pole_step_eV": POLE_STEP_EV,
        "number_of_poles": len(pole_grid()),
        "smoothness_alpha": SMOOTHNESS_ALPHA,
        "real_weight": REAL_WEIGHT,
        "imaginary_weight": IMAG_WEIGHT,
        "self_energy_broadening_gamma_eV": gamma_ev,
        "green_function_broadening_eta_eV": eta_ev,
        "fit_scope": "independent KS diagonal correlated self-energy elements",
    }

