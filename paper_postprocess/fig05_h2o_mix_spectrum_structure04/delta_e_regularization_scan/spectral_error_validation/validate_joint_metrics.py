"""Compare analytic-continuation settings using spectra and QP energies.

This is a read-only analysis of the full-state scan. It reports errors on the
common [-35, 35] eV interval and leaves all existing figures untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCAN_RESULTS = ROOT / "full_state_scan" / "results"
QP_RESULTS = ROOT / "qp_energy_validation" / "results"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def spectrum_metrics(energy: np.ndarray, target: np.ndarray, prediction: np.ndarray):
    """Return pointwise and integrated errors over the selected energy window."""
    difference = prediction - target
    target_area = np.trapezoid(np.abs(target), energy)
    abs_integral_error = np.trapezoid(np.abs(difference), energy)
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "integrated_absolute_error": float(abs_integral_error),
        "relative_integrated_absolute_error": float(abs_integral_error / target_area),
        "signed_integrated_error": float(np.trapezoid(difference, energy)),
        "target_area": float(target_area),
    }


def main() -> None:
    archive = np.load(SCAN_RESULTS / "full_state_scan_spectra.npz")
    energy = archive["energy_ev"]
    window = (energy >= -35.0) & (energy <= 35.0)
    energy_window = energy[window]

    qp_rows = json.loads(
        (QP_RESULTS / "qp_energy_validation.json").read_text(encoding="utf-8")
    )["results"]
    rows = []
    for delta_e in (1.0, 2.0, 4.0):
        for alpha in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            per_system = []
            for system in ("n3", "n4"):
                key_alpha = f"{alpha:.0e}"
                target = archive[f"{system}_target_d{delta_e:g}_a{key_alpha}"][window]
                prediction = archive[
                    f"{system}_prediction_d{delta_e:g}_a{key_alpha}"
                ][window]
                q = next(
                    item
                    for item in qp_rows
                    if item["system"] == system
                    and item["delta_E_eV"] == delta_e
                    and item["smoothness_alpha"] == alpha
                )
                per_system.append(
                    {
                        "system": system,
                        "spectrum": spectrum_metrics(
                            energy_window, target, prediction
                        ),
                        "qp_energy": {
                            "target_mae_eV": q["target"]["mae_eV"],
                            "prediction_mae_eV": q["prediction"]["mae_eV"],
                            "target_rmse_eV": q["target"]["rmse_eV"],
                            "prediction_rmse_eV": q["prediction"]["rmse_eV"],
                        },
                    }
                )

            def mean_metric(name: str) -> float:
                return float(
                    np.mean([item["spectrum"][name] for item in per_system])
                )

            rows.append(
                {
                    "delta_E_eV": delta_e,
                    "smoothness_alpha": alpha,
                    "spectrum_mean_mae": mean_metric("mae"),
                    "spectrum_mean_rmse": mean_metric("rmse"),
                    "spectrum_mean_integrated_absolute_error": mean_metric(
                        "integrated_absolute_error"
                    ),
                    "spectrum_mean_relative_integrated_absolute_error": mean_metric(
                        "relative_integrated_absolute_error"
                    ),
                    "qp_mean_target_mae_eV": float(
                        np.mean(
                            [item["qp_energy"]["target_mae_eV"] for item in per_system]
                        )
                    ),
                    "qp_mean_prediction_mae_eV": float(
                        np.mean(
                            [
                                item["qp_energy"]["prediction_mae_eV"]
                                for item in per_system
                            ]
                        )
                    ),
                    "qp_mean_both_mae_eV": float(
                        np.mean(
                            [
                                0.5
                                * (
                                    item["qp_energy"]["target_mae_eV"]
                                    + item["qp_energy"]["prediction_mae_eV"]
                                )
                                for item in per_system
                            ]
                        )
                    ),
                    "qp_mean_target_rmse_eV": float(
                        np.mean(
                            [
                                item["qp_energy"]["target_rmse_eV"]
                                for item in per_system
                            ]
                        )
                    ),
                    "qp_mean_prediction_rmse_eV": float(
                        np.mean(
                            [
                                item["qp_energy"]["prediction_rmse_eV"]
                                for item in per_system
                            ]
                        )
                    ),
                    "systems": per_system,
                }
            )

    # Equal-weight normalized score for energy and spectral agreement. Both
    # target and prediction QP errors contribute to the energy objective.
    min_qp = min(row["qp_mean_both_mae_eV"] for row in rows)
    min_spec = min(
        row["spectrum_mean_relative_integrated_absolute_error"] for row in rows
    )
    for row in rows:
        row["joint_score_equal_weight"] = float(
            0.5
            * row["qp_mean_both_mae_eV"]
            / min_qp
            + 0.5
            * row["spectrum_mean_relative_integrated_absolute_error"]
            / min_spec
        )

    ranked = sorted(
        rows,
        key=lambda row: (
            row["joint_score_equal_weight"],
            row["spectrum_mean_relative_integrated_absolute_error"],
        ),
    )
    report = {
        "energy_window_eV": [-35.0, 35.0],
        "spectrum_error_definition": (
            "pointwise and integrated absolute differences between prediction "
            "and target, averaged over n3 and n4"
        ),
        "joint_score_definition": (
            "equal-weight average of the mean target/prediction QP-energy MAE "
            "and normalized spectral integrated absolute error, each divided "
            "by its minimum"
        ),
        "recommended": ranked[0],
        "ranked_rows": ranked,
    }
    (OUT / "joint_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (OUT / "joint_metrics.csv").open("w", encoding="utf-8") as handle:
        handle.write(
            "delta_E_eV,alpha,qp_both_mae_eV,qp_prediction_mae_eV,spectrum_mae," 
            "spectrum_rmse,spectrum_relative_integrated_absolute_error,score\n"
        )
        for row in ranked:
            handle.write(
                f"{row['delta_E_eV']},{row['smoothness_alpha']},"
                f"{row['qp_mean_both_mae_eV']:.12g},"
                f"{row['qp_mean_prediction_mae_eV']:.12g},"
                f"{row['spectrum_mean_mae']:.12g},"
                f"{row['spectrum_mean_rmse']:.12g},"
                f"{row['spectrum_mean_relative_integrated_absolute_error']:.12g},"
                f"{row['joint_score_equal_weight']:.12g}\n"
            )
    print(json.dumps(report["recommended"], indent=2))


if __name__ == "__main__":
    main()
