#!/usr/bin/env python3
"""Diagnose the small-broadening Figure 7 spike and scan AC regularization."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE_SCRIPT = HERE / "static_reader.py"
LAMBDAS = [0.0, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8]
LABELS = ("target", "frequency_conditioned", "fixed_frequency")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_structure(calc, sid: int = 4):
    structure_dir = calc.FIG7_DATA / "structures" / f"structure_{sid}"
    lb, ub, mu_ha, h_ks, vxc, exx = calc.load_static_matrices(structure_dir)
    eigenvec = calc.read_elsi_from_archive(
        structure_dir / "matrix_data.tar.gz", "C_spin_01_kpt_000001.csc"
    )
    omega_imag = calc.read_self_energy_grid(structure_dir / "self_energy_grid.dat")
    omega_real, energy_ev = calc.make_frequency_grid()
    keep, relative_energy_ev = calc.state_mask(h_ks, mu_ha)
    arrays = {
        "target": np.load(calc.FIG7_DATA / f"sigmats_str{sid}.npy").squeeze(0),
        "frequency_conditioned": np.load(
            calc.FIG7_DATA / f"self_energy_k_str{sid}_single.npy"
        ).squeeze(0),
        "fixed_frequency": np.load(
            calc.FIG7_DATA / f"self_energy_k_str{sid}_tot.npy"
        ).squeeze(0),
    }
    sigma_ks_diagonal = {}
    for label, array in arrays.items():
        sigma_ks_diagonal[label] = np.asarray(
            [np.diag(np.conjugate(eigenvec.T) @ matrix @ eigenvec) for matrix in array]
        )
    return {
        "lb": lb,
        "ub": ub,
        "mu_ha": mu_ha,
        "h_ks": h_ks,
        "vxc": vxc,
        "exx": exx,
        "omega_imag": omega_imag,
        "omega_real": omega_real,
        "energy_ev": energy_ev,
        "keep": keep,
        "relative_energy_ev": relative_energy_ev,
        "arrays": arrays,
        "sigma_ks_diagonal": sigma_ks_diagonal,
    }


def evaluate(calc, data, label: str, lam: float):
    omega_real = data["omega_real"]
    z_real = omega_real - data["mu_ha"]
    diagonal_iw = data["sigma_ks_diagonal"][label]
    nstates = diagonal_iw.shape[1]
    per_state = np.zeros((len(omega_real), nstates), dtype=float)
    sigma_real_all = np.zeros((len(omega_real), nstates), dtype=complex)
    denominator_abs = np.zeros((len(omega_real), nstates), dtype=float)
    rational_denominator_abs = np.zeros((len(omega_real), nstates), dtype=float)

    for state in range(nstates):
        if lam == 0.0:
            fit = calc.stable_svd_fit(data["omega_imag"], diagonal_iw[:, state])
        else:
            fit = calc.ridge_fit(data["omega_imag"], diagonal_iw[:, state], lam=lam)
        sigma_real = calc.rational_eval(fit, z_real)
        sigma_real_all[:, state] = sigma_real
        numerator, denominator, x_scale, _ = fit
        del numerator
        u = np.asarray(z_real, dtype=np.complex128) / x_scale
        rational_denominator_abs[:, state] = np.abs(
            np.polynomial.polynomial.polyval(u, denominator)
        )
        green_inv = (
            omega_real
            + data["vxc"][state, state]
            + 1j * calc.SHIFT_HA
            - sigma_real
            - data["h_ks"][state, state]
            - data["exx"][state, state]
        )
        denominator_abs[:, state] = np.abs(green_inv)
        per_state[:, state] = -np.imag(1.0 / green_inv) / (np.pi * calc.HA2EV)

    keep = data["keep"]
    spectrum = np.sum(per_state[:, keep], axis=1)
    peak_index = int(np.argmax(spectrum))
    kept_indices = np.where(keep)[0]
    culprit_local = int(np.argmax(per_state[peak_index, keep]))
    culprit_state = int(kept_indices[culprit_local])
    return {
        "spectrum": spectrum,
        "per_state": per_state,
        "sigma_real": sigma_real_all,
        "green_denominator_abs": denominator_abs,
        "rational_denominator_abs": rational_denominator_abs,
        "peak_index": peak_index,
        "culprit_state": culprit_state,
    }


def rel_norm(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target) / max(np.linalg.norm(target), 1e-30))


def main() -> None:
    calc = load_module("fig07_calculation", SOURCE_SCRIPT)
    calc.SHIFT_HA = 0.5 / calc.HA2EV
    data = prepare_structure(calc, sid=4)

    imaginary_axis = {}
    target_nao = data["arrays"]["target"]
    target_diag = data["sigma_ks_diagonal"]["target"][:, data["keep"]]
    for label in LABELS[1:]:
        imaginary_axis[label] = {
            "relative_frobenius_nao": rel_norm(data["arrays"][label], target_nao),
            "relative_l2_kept_ks_diagonal": rel_norm(
                data["sigma_ks_diagonal"][label][:, data["keep"]], target_diag
            ),
        }

    rows = []
    spectra = {}
    detailed = {}
    baseline = {}
    for lam in LAMBDAS:
        detailed[lam] = {label: evaluate(calc, data, label, lam) for label in LABELS}
        spectra[lam] = {label: detailed[lam][label]["spectrum"] for label in LABELS}
        if lam == 0.0:
            baseline = spectra[lam]
        for label in LABELS:
            result = detailed[lam][label]
            spectrum = result["spectrum"]
            peak_index = result["peak_index"]
            culprit = result["culprit_state"]
            sigma_real = result["sigma_real"][:, data["keep"]]
            sigma_at_peak = result["sigma_real"][peak_index, culprit]
            green_denominator_at_peak = (
                data["omega_real"][peak_index]
                + data["vxc"][culprit, culprit]
                + 1j * calc.SHIFT_HA
                - sigma_at_peak
                - data["h_ks"][culprit, culprit]
                - data["exx"][culprit, culprit]
            )
            culprit_iw_error = (
                0.0
                if label == "target"
                else rel_norm(
                    data["sigma_ks_diagonal"][label][:, culprit],
                    data["sigma_ks_diagonal"]["target"][:, culprit],
                )
            )
            rows.append(
                {
                    "lambda": lam,
                    "label": label,
                    "max_spectrum": float(spectrum[peak_index]),
                    "peak_energy_eV": float(data["energy_ev"][peak_index]),
                    "culprit_state_local_1based": culprit + 1,
                    "culprit_state_global_1based": int(data["lb"] + culprit + 1),
                    "culprit_state_ks_energy_rel_mu_eV": float(
                        data["relative_energy_ev"][culprit]
                    ),
                    "culprit_iw_relative_l2_error": culprit_iw_error,
                    "sigma_at_peak_real_Ha": float(np.real(sigma_at_peak)),
                    "sigma_at_peak_imag_Ha": float(np.imag(sigma_at_peak)),
                    "green_denominator_at_peak_real_Ha": float(
                        np.real(green_denominator_at_peak)
                    ),
                    "green_denominator_at_peak_imag_Ha": float(
                        np.imag(green_denominator_at_peak)
                    ),
                    "max_positive_im_sigma_Ha": float(np.max(np.imag(sigma_real))),
                    "positive_im_sigma_fraction": float(np.mean(np.imag(sigma_real) > 0.0)),
                    "min_green_denominator_abs_Ha": float(
                        np.min(result["green_denominator_abs"][:, data["keep"]])
                    ),
                    "min_rational_denominator_abs": float(
                        np.min(result["rational_denominator_abs"][:, data["keep"]])
                    ),
                    "spectral_mae_vs_target_same_lambda": float(
                        np.mean(np.abs(spectrum - spectra[lam]["target"]))
                    ) if label != "target" else 0.0,
                    "spectral_mae_vs_lambda0_same_label": float(
                        np.mean(np.abs(spectrum - baseline[label]))
                    ) if baseline else 0.0,
                }
            )

    with (HERE / "lambda_scan_structure4.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "shift_eV": 0.5,
        "shift_Ha": calc.SHIFT_HA,
        "imaginary_axis_errors_structure4": imaginary_axis,
        "scan_rows": rows,
    }
    (HERE / "lambda_scan_structure4.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
        }
    )
    selected = [0.0, 1e-14, 1e-13, 1e-12, 1e-10, 1e-8]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.4), dpi=240, sharex=True, sharey=True)
    for ax, lam in zip(axes.flat, selected):
        ax.plot(data["energy_ev"], spectra[lam]["target"], color="#7ACCB5", lw=2.4, alpha=0.65, label="GW target")
        ax.plot(data["energy_ev"], spectra[lam]["frequency_conditioned"], color="#4c78a8", lw=0.8, ls="--", label="Frequency-conditioned")
        ax.plot(data["energy_ev"], spectra[lam]["fixed_frequency"], color="#f58518", lw=1.2, alpha=0.8, label="Fixed-frequency")
        title = r"$\lambda_{\mathrm{AC}}=0$" if lam == 0 else rf"$\lambda_{{\mathrm{{AC}}}}=10^{{{int(np.log10(lam))}}}$"
        ax.set_title(title)
        ax.set_xlim(-35, 35)
        ax.set_ylim(0, 2.6)
        ax.margins(x=0)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$A(\omega)$ (eV$^{-1}$)")
    for ax in axes[1, :]:
        ax.set_xlabel(r"$\omega$ (eV)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.10, top=0.90, wspace=0.0, hspace=0.22)
    fig.savefig(HERE / "lambda_scan_structure4_ymax26.png", dpi=240)
    plt.close(fig)

    print(json.dumps({"imaginary_axis": imaginary_axis, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
