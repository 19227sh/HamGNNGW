#!/usr/bin/env python3
"""Test a causal nonnegative spectral-density continuation for Figure 7.

The trial is deliberately separate from the manuscript workflow.  It uses
only the imaginary-axis Frequency-conditioned prediction to select the pole
support and smoothness through four-fold Matsubara holdout validation.  The
GW target is consulted only after parameter selection for evaluation.

For each retained KS-diagonal self-energy element, the fitted model is

    Sigma(z) = sum_j R_j / (z - E_j),  R_j >= 0.

The nonnegative residues make Im Sigma^R nonpositive on the real axis and
therefore enforce the scalar causal/Kramers-Kronig structure by construction.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls


HERE = Path(__file__).resolve().parent
DIAGNOSTIC_SCRIPT = HERE / "diagnose_lambda_scan.py"
SOURCE_SCRIPT = HERE / "static_reader.py"

STRUCTURE_ID = 4
CULPRIT_STATE = 37  # zero-based local KS-state index (state 38 in labels)
ANOMALOUS_ENERGY_EV = 22.17
LABELS = ("target", "frequency_conditioned", "fixed_frequency")

REAL_WEIGHT = 1.0
IMAG_WEIGHT = 0.5
N_FOLDS = 4
SUPPORTS_EV = ((-200.0, 300.0), (-300.0, 400.0), (-500.0, 800.0))
ALPHAS = (0.0, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1)
POLE_STEP_EV = 4.0
SELF_ENERGY_BROADENING_EV = 0.5
GREEN_BROADENING_EV = 0.5

COLORS = {
    "target": "#4C956C",
    "frequency_conditioned": "#3B6EA8",
    "fixed_frequency": "#D97706",
    "causal": "#B5443C",
    "neutral": "#252525",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def support_grid(lower_ev: float, upper_ev: float) -> np.ndarray:
    count = int(round((upper_ev - lower_ev) / POLE_STEP_EV)) + 1
    return np.linspace(lower_ev, upper_ev, count)


def spectral_kernel(z_ev: np.ndarray, poles_ev: np.ndarray) -> np.ndarray:
    z = np.asarray(z_ev, dtype=np.complex128)
    return 1.0 / (z[:, None] - poles_ev[None, :])


def second_difference(n_values: int) -> np.ndarray:
    return np.diff(np.eye(n_values), n=2, axis=0)


def make_fit_matrix(
    kernel: np.ndarray, difference: np.ndarray, alpha: float
) -> np.ndarray:
    blocks = [REAL_WEIGHT * kernel.real, IMAG_WEIGHT * kernel.imag]
    if alpha > 0.0:
        blocks.append(np.sqrt(alpha) * difference)
    return np.vstack(blocks)


def make_fit_vector(values: np.ndarray, n_regularization_rows: int) -> np.ndarray:
    blocks = [REAL_WEIGHT * values.real, IMAG_WEIGHT * values.imag]
    if n_regularization_rows:
        blocks.append(np.zeros(n_regularization_rows))
    return np.concatenate(blocks)


def solve_residues(
    fit_matrix: np.ndarray,
    values: np.ndarray,
    n_regularization_rows: int,
) -> np.ndarray:
    vector = make_fit_vector(values, n_regularization_rows)
    residues, _ = nnls(fit_matrix, vector, maxiter=10000)
    return residues


def weighted_components(values: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [REAL_WEIGHT * values.real.ravel(), IMAG_WEIGHT * values.imag.ravel()]
    )


def relative_l2(values: np.ndarray, reference: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(reference)), 1.0e-30)
    return float(np.linalg.norm(values - reference) / denominator)


def weighted_relative_l2(values: np.ndarray, reference: np.ndarray) -> float:
    error = weighted_components(values - reference)
    baseline = weighted_components(reference)
    denominator = max(float(np.linalg.norm(baseline)), 1.0e-30)
    return float(np.linalg.norm(error) / denominator)


def cross_validate(
    omega_imag_ev: np.ndarray, values_ev: np.ndarray
) -> tuple[list[dict], dict]:
    """Select hyperparameters without consulting the GW target."""
    fold_ids = np.arange(len(omega_imag_ev)) % N_FOLDS
    rows: list[dict] = []

    for lower_ev, upper_ev in SUPPORTS_EV:
        poles = support_grid(lower_ev, upper_ev)
        difference = second_difference(len(poles))
        for alpha in ALPHAS:
            total_error_ss = 0.0
            total_signal_ss = 0.0
            fold_scores = []
            state_scores = []
            for fold in range(N_FOLDS):
                validation = fold_ids == fold
                training = ~validation
                train_kernel = spectral_kernel(
                    1j * omega_imag_ev[training], poles
                )
                validation_kernel = spectral_kernel(
                    1j * omega_imag_ev[validation], poles
                )
                fit_matrix = make_fit_matrix(train_kernel, difference, alpha)
                n_regularization_rows = (
                    difference.shape[0] if alpha > 0.0 else 0
                )
                fold_error_ss = 0.0
                fold_signal_ss = 0.0

                for state in range(values_ev.shape[1]):
                    residues = solve_residues(
                        fit_matrix,
                        values_ev[training, state],
                        n_regularization_rows,
                    )
                    prediction = validation_kernel @ residues
                    error_vector = weighted_components(
                        prediction - values_ev[validation, state]
                    )
                    signal_vector = weighted_components(
                        values_ev[validation, state]
                    )
                    error_ss = float(error_vector @ error_vector)
                    signal_ss = float(signal_vector @ signal_vector)
                    fold_error_ss += error_ss
                    fold_signal_ss += signal_ss
                    state_scores.append(
                        np.sqrt(error_ss / max(signal_ss, 1.0e-30))
                    )

                total_error_ss += fold_error_ss
                total_signal_ss += fold_signal_ss
                fold_scores.append(
                    np.sqrt(fold_error_ss / max(fold_signal_ss, 1.0e-30))
                )

            rows.append(
                {
                    "support_min_eV": lower_ev,
                    "support_max_eV": upper_ev,
                    "pole_step_eV": POLE_STEP_EV,
                    "n_poles": len(poles),
                    "alpha": alpha,
                    "pooled_weighted_relative_error": float(
                        np.sqrt(total_error_ss / total_signal_ss)
                    ),
                    "mean_fold_error": float(np.mean(fold_scores)),
                    "std_fold_error": float(np.std(fold_scores, ddof=1)),
                    "mean_state_fold_error": float(np.mean(state_scores)),
                    "median_state_fold_error": float(np.median(state_scores)),
                }
            )

    selected = min(rows, key=lambda row: row["pooled_weighted_relative_error"])
    return rows, selected


def fit_label(
    omega_imag_ev: np.ndarray,
    values_ev: np.ndarray,
    z_real_ev: np.ndarray,
    poles_ev: np.ndarray,
    alpha: float,
) -> dict:
    imag_kernel = spectral_kernel(1j * omega_imag_ev, poles_ev)
    real_kernel = spectral_kernel(
        z_real_ev + 1j * SELF_ENERGY_BROADENING_EV, poles_ev
    )
    difference = second_difference(len(poles_ev))
    fit_matrix = make_fit_matrix(imag_kernel, difference, alpha)
    n_regularization_rows = difference.shape[0] if alpha > 0.0 else 0
    residues = np.empty((values_ev.shape[1], len(poles_ev)))

    for state in range(values_ev.shape[1]):
        residues[state] = solve_residues(
            fit_matrix, values_ev[:, state], n_regularization_rows
        )

    return {
        "residues": residues,
        "matsubara_fit_ev": imag_kernel @ residues.T,
        "real_axis_ev": real_kernel @ residues.T,
    }


def spectrum_from_sigma(
    calc,
    data: dict,
    sigma_real_ev: np.ndarray,
    kept_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    per_state = np.empty_like(sigma_real_ev.real)
    for column, state in enumerate(kept_indices):
        denominator = (
            data["omega_real"]
            + data["vxc"][state, state]
            + 1j * GREEN_BROADENING_EV / calc.HA2EV
            - sigma_real_ev[:, column] / calc.HA2EV
            - data["h_ks"][state, state]
            - data["exx"][state, state]
        )
        per_state[:, column] = (
            -np.imag(1.0 / denominator) / (np.pi * calc.HA2EV)
        )
    return np.sum(per_state, axis=1), per_state


def spectrum_summary(energy_ev: np.ndarray, spectrum: np.ndarray) -> dict:
    peak = int(np.argmax(spectrum))
    return {
        "minimum_eV_inverse": float(np.min(spectrum)),
        "maximum_eV_inverse": float(spectrum[peak]),
        "peak_energy_eV": float(energy_ev[peak]),
        "negative_sample_fraction": float(np.mean(spectrum < -1.0e-8)),
        "integral_in_display_window": float(
            np.trapezoid(spectrum, energy_ev)
        ),
    }


def comparison_summary(values: np.ndarray, reference: np.ndarray) -> dict:
    delta = values - reference
    return {
        "mae_eV_inverse": float(np.mean(np.abs(delta))),
        "rmse_eV_inverse": float(np.sqrt(np.mean(delta**2))),
        "max_abs_error_eV_inverse": float(np.max(np.abs(delta))),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_array_csv(path: Path, header: str, columns: list[np.ndarray]) -> None:
    np.savetxt(
        path,
        np.column_stack(columns),
        delimiter=",",
        header=header,
        comments="",
    )


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.solid_capstyle": "round",
        }
    )


def draw_cross_validation(rows: list[dict], selected: dict) -> None:
    configure_plotting()
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=240)
    x = np.arange(len(ALPHAS))
    alpha_labels = ["0"] + [rf"$10^{{{int(np.log10(a))}}}$" for a in ALPHAS[1:]]
    markers = ("o", "s", "^")
    for marker, support in zip(markers, SUPPORTS_EV):
        subset = [
            row
            for row in rows
            if row["support_min_eV"] == support[0]
            and row["support_max_eV"] == support[1]
        ]
        scores = [100.0 * row["pooled_weighted_relative_error"] for row in subset]
        ax.plot(
            x,
            scores,
            marker=marker,
            ms=4.2,
            lw=1.2,
            label=rf"[{support[0]:.0f}, {support[1]:.0f}] eV",
        )

    selected_x = ALPHAS.index(selected["alpha"])
    ax.scatter(
        [selected_x],
        [100.0 * selected["pooled_weighted_relative_error"]],
        s=72,
        facecolors="none",
        edgecolors=COLORS["causal"],
        linewidths=1.5,
        zorder=5,
        label="Selected",
    )
    ax.set_xticks(x, alpha_labels)
    ax.set_xlabel(r"Smoothness parameter $\alpha$")
    ax.set_ylabel("Held-out weighted relative error (%)")
    ax.set_title("Four-fold Matsubara validation (Frequency-conditioned only)")
    ax.legend(frameon=False, ncol=2)
    ax.margins(x=0.04)
    fig.tight_layout()
    fig.savefig(HERE / "01_matsubara_holdout_validation.png", dpi=240)
    fig.savefig(HERE / "01_matsubara_holdout_validation.pdf")
    plt.close(fig)


def draw_matsubara_fit(
    omega_imag_ev: np.ndarray,
    raw: dict[str, np.ndarray],
    fitted: dict[str, dict],
    culprit_column: int,
) -> None:
    configure_plotting()
    fig, axes = plt.subplots(2, 1, figsize=(6.7, 5.4), dpi=240, sharex=True)
    labels = {
        "target": "GW target",
        "frequency_conditioned": "Frequency-conditioned",
    }
    markers = {"target": "o", "frequency_conditioned": "s"}
    for label in ("target", "frequency_conditioned"):
        values = raw[label][:, culprit_column]
        fit = fitted[label]["matsubara_fit_ev"][:, culprit_column]
        color = COLORS[label]
        axes[0].plot(
            omega_imag_ev,
            values.real,
            linestyle="none",
            marker=markers[label],
            ms=3.4,
            mfc="none",
            mec=color,
            label=f"{labels[label]} data",
        )
        axes[0].plot(
            omega_imag_ev,
            fit.real,
            color=color,
            lw=1.3,
            label=f"{labels[label]} causal fit",
        )
        axes[1].plot(
            omega_imag_ev,
            values.imag,
            linestyle="none",
            marker=markers[label],
            ms=3.4,
            mfc="none",
            mec=color,
        )
        axes[1].plot(omega_imag_ev, fit.imag, color=color, lw=1.3)

    axes[0].set_ylabel(r"Re $\Sigma(i\omega_n)$ (eV)")
    axes[1].set_ylabel(r"Im $\Sigma(i\omega_n)$ (eV)")
    axes[1].set_xlabel(r"$\omega_n$ (eV)")
    axes[0].set_xscale("log")
    axes[0].set_title("Structure 4, state 38: imaginary-axis fit")
    axes[0].legend(frameon=False, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "02_state38_matsubara_fit.png", dpi=240)
    fig.savefig(HERE / "02_state38_matsubara_fit.pdf")
    plt.close(fig)


def draw_state38_real_axis(
    calc,
    data: dict,
    original: dict[str, dict],
    causal: dict[str, dict],
    causal_per_state: dict[str, np.ndarray],
    culprit_column: int,
) -> None:
    configure_plotting()
    energy = data["energy_ev"]
    target_original_sigma = (
        original["target"]["sigma_real"][:, CULPRIT_STATE] * calc.HA2EV
    )
    fc_original_sigma = (
        original["frequency_conditioned"]["sigma_real"][:, CULPRIT_STATE]
        * calc.HA2EV
    )
    target_causal_sigma = causal["target"]["real_axis_ev"][:, culprit_column]
    fc_causal_sigma = causal["frequency_conditioned"]["real_axis_ev"][
        :, culprit_column
    ]

    target_original_spectrum = original["target"]["per_state"][
        :, CULPRIT_STATE
    ]
    fc_original_spectrum = original["frequency_conditioned"]["per_state"][
        :, CULPRIT_STATE
    ]
    target_causal_spectrum = causal_per_state["target"][:, culprit_column]
    fc_causal_spectrum = causal_per_state["frequency_conditioned"][
        :, culprit_column
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2), dpi=240, sharex=True)
    common = [
        ("GW target, original", target_original_sigma, COLORS["target"], "-", 1.8),
        (
            "Frequency-conditioned, original",
            fc_original_sigma,
            COLORS["frequency_conditioned"],
            "--",
            1.0,
        ),
        ("GW target, causal", target_causal_sigma, COLORS["neutral"], "-", 1.0),
        (
            "Frequency-conditioned, causal",
            fc_causal_sigma,
            COLORS["causal"],
            "--",
            1.3,
        ),
    ]
    for label, values, color, linestyle, linewidth in common:
        axes[0, 0].plot(
            energy,
            values.real,
            color=color,
            ls=linestyle,
            lw=linewidth,
            label=label,
        )
        axes[0, 1].plot(
            energy,
            values.imag,
            color=color,
            ls=linestyle,
            lw=linewidth,
        )

    spectrum_lines = [
        (
            "GW target, original",
            target_original_spectrum,
            COLORS["target"],
            "-",
            1.8,
        ),
        (
            "Frequency-conditioned, original",
            fc_original_spectrum,
            COLORS["frequency_conditioned"],
            "--",
            1.0,
        ),
        (
            "GW target, causal",
            target_causal_spectrum,
            COLORS["neutral"],
            "-",
            1.0,
        ),
        (
            "Frequency-conditioned, causal",
            fc_causal_spectrum,
            COLORS["causal"],
            "--",
            1.3,
        ),
    ]
    for _, values, color, linestyle, linewidth in spectrum_lines:
        axes[1, 0].plot(
            energy, values, color=color, ls=linestyle, lw=linewidth
        )
        axes[1, 1].plot(
            energy, values, color=color, ls=linestyle, lw=linewidth
        )

    axes[0, 0].set_title(r"(a) Re $\Sigma^R$")
    axes[0, 1].set_title(r"(b) Im $\Sigma^R$")
    axes[1, 0].set_title("(c) State-resolved spectrum, full scale")
    axes[1, 1].set_title("(d) State-resolved spectrum, magnified")
    axes[0, 0].set_ylabel(r"Re $\Sigma^R$ (eV)")
    axes[0, 1].set_ylabel(r"Im $\Sigma^R$ (eV)")
    axes[1, 0].set_ylabel(r"$A_{38}(\omega)$ (eV$^{-1}$)")
    axes[1, 1].set_ylabel(r"$A_{38}(\omega)$ (eV$^{-1}$)")
    axes[1, 0].set_xlabel(r"$\omega$ (eV)")
    axes[1, 1].set_xlabel(r"$\omega$ (eV)")
    axes[1, 1].set_ylim(-0.02, 0.36)
    for ax in axes.flat:
        ax.set_xlim(-35.0, 35.0)
        ax.margins(x=0)
    axes[0, 0].legend(frameon=False, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "03_state38_real_axis_comparison.png", dpi=240)
    fig.savefig(HERE / "03_state38_real_axis_comparison.pdf")
    plt.close(fig)


def draw_total_spectra(
    data: dict,
    original_spectra: dict[str, np.ndarray],
    causal_spectra: dict[str, np.ndarray],
) -> None:
    configure_plotting()
    energy = data["energy_ev"]
    styles = {
        "target": ("GW target", "-", 2.0),
        "frequency_conditioned": ("Frequency-conditioned", "--", 1.1),
        "fixed_frequency": ("Fixed-frequency", "-.", 1.1),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=240, sharex=True)
    for label in LABELS:
        text, linestyle, linewidth = styles[label]
        axes[0].plot(
            energy,
            original_spectra[label],
            color=COLORS[label],
            ls=linestyle,
            lw=linewidth,
            label=text,
        )
        axes[1].plot(
            energy,
            causal_spectra[label],
            color=COLORS[label],
            ls=linestyle,
            lw=linewidth,
            label=text,
        )

    axes[0].set_title("(a) Original unconstrained continuation")
    axes[1].set_title("(b) Causal nonnegative spectral fit")
    axes[0].set_ylim(-1.0, 40.0)
    causal_max = max(float(np.max(values)) for values in causal_spectra.values())
    axes[1].set_ylim(-0.05, 1.08 * causal_max)
    for ax in axes:
        ax.set_xlim(-35.0, 35.0)
        ax.margins(x=0)
        ax.set_xlabel(r"$\omega$ (eV)")
        ax.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "04_structure4_total_spectrum_comparison.png", dpi=240)
    fig.savefig(HERE / "04_structure4_total_spectrum_comparison.pdf")
    plt.close(fig)


def main() -> None:
    calc = load_module("fig07_calculation", SOURCE_SCRIPT)
    diagnostic = load_module("fig07_diagnostic", DIAGNOSTIC_SCRIPT)
    calc.SHIFT_HA = GREEN_BROADENING_EV / calc.HA2EV
    data = diagnostic.prepare_structure(calc, sid=STRUCTURE_ID)
    kept_indices = np.flatnonzero(data["keep"])
    culprit_positions = np.flatnonzero(kept_indices == CULPRIT_STATE)
    if len(culprit_positions) != 1:
        raise ValueError("State 38 is not present exactly once in the retained set")
    culprit_column = int(culprit_positions[0])

    omega_imag_ev = data["omega_imag"] * calc.HA2EV
    raw_ev = {
        label: data["sigma_ks_diagonal"][label][:, kept_indices] * calc.HA2EV
        for label in LABELS
    }

    cv_rows, selected = cross_validate(
        omega_imag_ev, raw_ev["frequency_conditioned"]
    )
    write_csv(HERE / "cross_validation.csv", cv_rows)
    poles_ev = support_grid(
        selected["support_min_eV"], selected["support_max_eV"]
    )
    z_real_ev = (data["omega_real"] - data["mu_ha"]) * calc.HA2EV
    causal = {
        label: fit_label(
            omega_imag_ev,
            raw_ev[label],
            z_real_ev,
            poles_ev,
            selected["alpha"],
        )
        for label in LABELS
    }

    original = {
        label: diagnostic.evaluate(calc, data, label, 0.0) for label in LABELS
    }
    original_spectra = {
        label: original[label]["spectrum"] for label in LABELS
    }
    causal_spectra = {}
    causal_per_state = {}
    for label in LABELS:
        causal_spectra[label], causal_per_state[label] = spectrum_from_sigma(
            calc, data, causal[label]["real_axis_ev"], kept_indices
        )

    draw_cross_validation(cv_rows, selected)
    draw_matsubara_fit(omega_imag_ev, raw_ev, causal, culprit_column)
    draw_state38_real_axis(
        calc,
        data,
        original,
        causal,
        causal_per_state,
        culprit_column,
    )
    draw_total_spectra(data, original_spectra, causal_spectra)

    save_array_csv(
        HERE / "state38_matsubara_fit.csv",
        (
            "omega_n_eV,target_raw_re_eV,target_raw_im_eV,target_fit_re_eV,"
            "target_fit_im_eV,frequency_conditioned_raw_re_eV,"
            "frequency_conditioned_raw_im_eV,frequency_conditioned_fit_re_eV,"
            "frequency_conditioned_fit_im_eV,fixed_frequency_raw_re_eV,"
            "fixed_frequency_raw_im_eV,fixed_frequency_fit_re_eV,"
            "fixed_frequency_fit_im_eV"
        ),
        [
            omega_imag_ev,
            raw_ev["target"][:, culprit_column].real,
            raw_ev["target"][:, culprit_column].imag,
            causal["target"]["matsubara_fit_ev"][:, culprit_column].real,
            causal["target"]["matsubara_fit_ev"][:, culprit_column].imag,
            raw_ev["frequency_conditioned"][:, culprit_column].real,
            raw_ev["frequency_conditioned"][:, culprit_column].imag,
            causal["frequency_conditioned"]["matsubara_fit_ev"][
                :, culprit_column
            ].real,
            causal["frequency_conditioned"]["matsubara_fit_ev"][
                :, culprit_column
            ].imag,
            raw_ev["fixed_frequency"][:, culprit_column].real,
            raw_ev["fixed_frequency"][:, culprit_column].imag,
            causal["fixed_frequency"]["matsubara_fit_ev"][:, culprit_column].real,
            causal["fixed_frequency"]["matsubara_fit_ev"][:, culprit_column].imag,
        ],
    )
    save_array_csv(
        HERE / "state38_real_axis.csv",
        (
            "omega_eV,target_original_sigma_re_eV,target_original_sigma_im_eV,"
            "frequency_conditioned_original_sigma_re_eV,"
            "frequency_conditioned_original_sigma_im_eV,"
            "target_causal_sigma_re_eV,target_causal_sigma_im_eV,"
            "frequency_conditioned_causal_sigma_re_eV,"
            "frequency_conditioned_causal_sigma_im_eV,"
            "target_original_A_eV_inverse,"
            "frequency_conditioned_original_A_eV_inverse,"
            "target_causal_A_eV_inverse,"
            "frequency_conditioned_causal_A_eV_inverse"
        ),
        [
            data["energy_ev"],
            (original["target"]["sigma_real"][:, CULPRIT_STATE] * calc.HA2EV).real,
            (original["target"]["sigma_real"][:, CULPRIT_STATE] * calc.HA2EV).imag,
            (
                original["frequency_conditioned"]["sigma_real"][:, CULPRIT_STATE]
                * calc.HA2EV
            ).real,
            (
                original["frequency_conditioned"]["sigma_real"][:, CULPRIT_STATE]
                * calc.HA2EV
            ).imag,
            causal["target"]["real_axis_ev"][:, culprit_column].real,
            causal["target"]["real_axis_ev"][:, culprit_column].imag,
            causal["frequency_conditioned"]["real_axis_ev"][
                :, culprit_column
            ].real,
            causal["frequency_conditioned"]["real_axis_ev"][
                :, culprit_column
            ].imag,
            original["target"]["per_state"][:, CULPRIT_STATE],
            original["frequency_conditioned"]["per_state"][:, CULPRIT_STATE],
            causal_per_state["target"][:, culprit_column],
            causal_per_state["frequency_conditioned"][:, culprit_column],
        ],
    )
    save_array_csv(
        HERE / "structure4_total_spectra.csv",
        (
            "omega_eV,target_original,frequency_conditioned_original,"
            "fixed_frequency_original,target_causal,"
            "frequency_conditioned_causal,fixed_frequency_causal"
        ),
        [
            data["energy_ev"],
            original_spectra["target"],
            original_spectra["frequency_conditioned"],
            original_spectra["fixed_frequency"],
            causal_spectra["target"],
            causal_spectra["frequency_conditioned"],
            causal_spectra["fixed_frequency"],
        ],
    )
    save_array_csv(
        HERE / "state38_nonnegative_residues.csv",
        "pole_energy_eV,target_residue_eV2,frequency_conditioned_residue_eV2,fixed_frequency_residue_eV2",
        [
            poles_ev,
            causal["target"]["residues"][culprit_column],
            causal["frequency_conditioned"]["residues"][culprit_column],
            causal["fixed_frequency"]["residues"][culprit_column],
        ],
    )

    energy_index = int(
        np.argmin(np.abs(data["energy_ev"] - ANOMALOUS_ENERGY_EV))
    )
    state38_report = {}
    for label in LABELS:
        raw_state = raw_ev[label][:, culprit_column]
        fit_state = causal[label]["matsubara_fit_ev"][:, culprit_column]
        state38_report[label] = {
            "matsubara_self_fit_relative_l2": relative_l2(
                fit_state, raw_state
            ),
            "matsubara_self_fit_weighted_relative_l2": weighted_relative_l2(
                fit_state, raw_state
            ),
            "maximum_positive_im_sigma_real_axis_eV": float(
                max(
                    0.0,
                    np.max(
                        causal[label]["real_axis_ev"][:, culprit_column].imag
                    ),
                )
            ),
            "causal_state_spectrum": spectrum_summary(
                data["energy_ev"], causal_per_state[label][:, culprit_column]
            ),
            "original_state_spectrum": spectrum_summary(
                data["energy_ev"],
                original[label]["per_state"][:, CULPRIT_STATE],
            ),
        }

    all_state_report = {}
    for label in LABELS:
        all_state_report[label] = {
            "matsubara_self_fit_relative_l2": relative_l2(
                causal[label]["matsubara_fit_ev"], raw_ev[label]
            ),
            "matsubara_self_fit_weighted_relative_l2": weighted_relative_l2(
                causal[label]["matsubara_fit_ev"], raw_ev[label]
            ),
            "maximum_positive_im_sigma_real_axis_eV": float(
                max(0.0, np.max(causal[label]["real_axis_ev"].imag))
            ),
            "positive_im_sigma_real_axis_fraction": float(
                np.mean(causal[label]["real_axis_ev"].imag > 1.0e-10)
            ),
            "original_total_spectrum": spectrum_summary(
                data["energy_ev"], original_spectra[label]
            ),
            "causal_total_spectrum": spectrum_summary(
                data["energy_ev"], causal_spectra[label]
            ),
        }

    report = {
        "scope": (
            "Figure 7 structure 4 only. This is a local diagnostic; no "
            "manuscript or existing Figure 7 files were modified."
        ),
        "model": "Sigma(z) = sum_j R_j / (z - E_j), with R_j >= 0",
        "limitation": (
            "The constraint is applied independently to KS-basis diagonal "
            "elements. It does not enforce positive-semidefinite matrix "
            "spectral density for the full self-energy matrix."
        ),
        "selection_protocol": {
            "data_used": (
                "Frequency-conditioned Matsubara self-energy only; the GW "
                "target is excluded from hyperparameter selection."
            ),
            "folds": N_FOLDS,
            "fold_assignment": "Matsubara index modulo 4",
            "real_part_weight": REAL_WEIGHT,
            "imaginary_part_weight": IMAG_WEIGHT,
            "criterion": "minimum pooled weighted held-out relative L2 error",
            "selected": selected,
        },
        "evaluation_parameters": {
            "self_energy_broadening_gamma_eV": SELF_ENERGY_BROADENING_EV,
            "green_function_broadening_eta_eV": GREEN_BROADENING_EV,
            "retained_states": int(len(kept_indices)),
            "state_energy_cutoff_eV": 20.0,
        },
        "imaginary_axis_input_errors": {
            "frequency_conditioned_vs_target_relative_l2": relative_l2(
                raw_ev["frequency_conditioned"], raw_ev["target"]
            ),
            "fixed_frequency_vs_target_relative_l2": relative_l2(
                raw_ev["fixed_frequency"], raw_ev["target"]
            ),
            "causal_frequency_conditioned_fit_vs_raw_target_relative_l2": relative_l2(
                causal["frequency_conditioned"]["matsubara_fit_ev"],
                raw_ev["target"],
            ),
            "causal_fixed_frequency_fit_vs_raw_target_relative_l2": relative_l2(
                causal["fixed_frequency"]["matsubara_fit_ev"],
                raw_ev["target"],
            ),
        },
        "state38": state38_report,
        "all_retained_states": all_state_report,
        "spectrum_comparisons": {
            "original_frequency_conditioned_vs_original_target": comparison_summary(
                original_spectra["frequency_conditioned"],
                original_spectra["target"],
            ),
            "causal_frequency_conditioned_vs_causal_target": comparison_summary(
                causal_spectra["frequency_conditioned"],
                causal_spectra["target"],
            ),
            "causal_frequency_conditioned_vs_original_target": comparison_summary(
                causal_spectra["frequency_conditioned"],
                original_spectra["target"],
            ),
        },
        "anomalous_energy_sample": {
            "requested_energy_eV": ANOMALOUS_ENERGY_EV,
            "sampled_energy_eV": float(data["energy_ev"][energy_index]),
            "original_target_A_eV_inverse": float(
                original_spectra["target"][energy_index]
            ),
            "original_frequency_conditioned_A_eV_inverse": float(
                original_spectra["frequency_conditioned"][energy_index]
            ),
            "causal_target_A_eV_inverse": float(
                causal_spectra["target"][energy_index]
            ),
            "causal_frequency_conditioned_A_eV_inverse": float(
                causal_spectra["frequency_conditioned"][energy_index]
            ),
        },
        "outputs": {
            "holdout_figure": str(HERE / "01_matsubara_holdout_validation.png"),
            "state38_matsubara_figure": str(HERE / "02_state38_matsubara_fit.png"),
            "state38_real_axis_figure": str(
                HERE / "03_state38_real_axis_comparison.png"
            ),
            "total_spectrum_figure": str(
                HERE / "04_structure4_total_spectrum_comparison.png"
            ),
        },
    }
    (HERE / "causal_trial_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
