from __future__ import annotations

import csv
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D


SCRIPT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = SCRIPT_ROOT.parent
OUTPUT_ROOT = SOURCE_ROOT / "final"
FIG04_ROOT = SOURCE_ROOT / "data" / "dimer"
FIG05_ROOT = SOURCE_ROOT

sys.path.insert(0, str(SCRIPT_ROOT))
from plot_style import apply_paper_style  # noqa: E402
import causal_spectral_continuation as continuation  # noqa: E402
from causal_spectral_continuation import calculate_causal_spectrum  # noqa: E402

DISPLAY_MIN_EV = -35.0
DISPLAY_MAX_EV = 50.0
TRACE_XMIN = 0.01528400253862803
TRACE_XMAX = 10000.0
FIGURE_DPI = 300
FONT_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8
TRACE_COLORS = OrderedDict(
    [
        ("H2O", "#4c78a8"),
        ("(H2O)2", "#009e73"),
        ("(H2O)3", "#c44e52"),
        ("(H2O)4", "#8063b8"),
    ]
)
TARGET_COLOR = "#4f8fbd"
TARGET_ALPHA = 0.82
PREDICTION_COLOR = "#ff7f0e"
HA2EV = 27.21138602
DELTA_E_EV = 1.0


def formatted_system_label(system: str) -> str:
    return {
        "H2O": r"$\mathrm{H_2O}$",
        "(H2O)2": r"$(\mathrm{H_2O})_2$",
        "(H2O)3": r"$(\mathrm{H_2O})_3$",
        "(H2O)4": r"$(\mathrm{H_2O})_4$",
    }[system]


def load_trace() -> OrderedDict[str, dict[str, list[float]]]:
    path = FIG05_ROOT / "data" / "trace" / "figure5_trace_data.csv"
    data: OrderedDict[str, dict[str, list[float]]] = OrderedDict()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            system = row["system"]
            data.setdefault(system, {"omega": [], "target": [], "prediction": []})
            data[system]["omega"].append(float(row["omega_ev"]))
            data[system]["target"].append(float(row["target_trace_ev"]))
            data[system]["prediction"].append(float(row["prediction_trace_ev"]))

    # The n3 rows in the legacy combined CSV were generated from a stale
    # prediction.  Use the independently reconstructed trace as the source
    # of truth for Figure 4 and keep the other cluster sizes unchanged.
    current_n3 = FIG05_ROOT / "data" / "trace" / "n3_trace_current.csv"
    if current_n3.exists():
        values = {"omega": [], "target": [], "prediction": []}
        with current_n3.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                values["omega"].append(float(row["omega_ev"]))
                values["target"].append(float(row["target_trace_ev"]))
                values["prediction"].append(float(row["prediction_trace_ev"]))
        data["(H2O)3"] = values
    return data


def configure_style() -> None:
    apply_paper_style(
        **{
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
        }
    )


def draw_trace(axis: plt.Axes, data: OrderedDict[str, dict[str, list[float]]]) -> None:
    for system, values in data.items():
        color = TRACE_COLORS[system]
        omega = np.asarray(values["omega"])
        target = np.asarray(values["target"])
        prediction = np.asarray(values["prediction"])
        mask = (omega >= TRACE_XMIN) & (omega <= TRACE_XMAX)
        axis.plot(omega[mask], target[mask], color=color, lw=1.35, marker="o", markersize=3.0)
        axis.plot(
            omega[mask],
            prediction[mask],
            color=color,
            lw=1.35,
            marker="s",
            markersize=2.8,
            markerfacecolor="white",
            markeredgewidth=0.9,
            alpha=0.94,
        )
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(mticker.LogLocator(base=10.0))
    axis.xaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10.0))
    axis.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    axis.set_xlim(TRACE_XMIN, TRACE_XMAX)
    axis.set_xlabel(r"$\omega$ (eV)")
    axis.set_ylabel(r"$\mathrm{Tr}\,\mathrm{Re}\,\Sigma(i\omega)$ (eV)")
    axis.tick_params(direction="out")
    axis.legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.35, marker="o", markersize=3.0, label="Target"),
            Line2D(
                [0],
                [0],
                color="black",
                lw=1.35,
                marker="s",
                markersize=2.8,
                markerfacecolor="white",
                markeredgewidth=0.9,
                label="Prediction",
            ),
        ],
        loc="lower left",
        frameon=True,
        fontsize=LEGEND_SIZE,
        handlelength=2.0,
        borderpad=0.35,
        labelspacing=0.25,
        handletextpad=0.55,
    )


def draw_spectrum(
    axis: plt.Axes,
    energy: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    panel_label: str,
    show_legend: bool,
) -> None:
    axis.plot(energy, target, color=TARGET_COLOR, lw=1.8, alpha=TARGET_ALPHA, label="Target")
    axis.plot(energy, prediction, color=PREDICTION_COLOR, lw=1.0, label="Prediction")
    axis.set_xlim(DISPLAY_MIN_EV, DISPLAY_MAX_EV)
    axis.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40, 50])
    axis.margins(x=0.015)
    axis.set_ylabel(r"$A(\omega-\mu)$ (eV$^{-1}$)")
    axis.tick_params(direction="out")
    axis.text(0.96, 0.92, panel_label, transform=axis.transAxes, ha="right", va="top")
    if show_legend:
        axis.legend(
            loc="upper left",
            frameon=True,
            handlelength=2.3,
            borderpad=0.35,
            labelspacing=0.2,
            handletextpad=0.5,
            fontsize=LEGEND_SIZE,
        )


def save_standalone_trace(data: OrderedDict[str, dict[str, list[float]]]) -> Path:
    figure = plt.figure(figsize=(3.35, 3.0), dpi=FIGURE_DPI)
    axis = figure.add_subplot(1, 1, 1)
    draw_trace(axis, data)
    figure.legend(
        handles=[
            Line2D([0], [0], color=color, lw=1.8, label=formatted_system_label(system))
            for system, color in TRACE_COLORS.items()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
        fontsize=LEGEND_SIZE,
        columnspacing=1.0,
        handlelength=2.0,
    )
    figure.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.73)
    output = OUTPUT_ROOT / "fig04_h2o_cluster_trace_extracted.png"
    figure.savefig(output, dpi=FIGURE_DPI)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)
    return output


def load_extended_dimer_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-evaluate the dimer on the same relative-energy grid as n3/n4."""
    source = np.load(FIG04_ROOT / "dimer_structure7_ks.npz")
    mu = float(source["chemical_potential_ha"])
    energy_rel = np.arange(DISPLAY_MIN_EV, DISPLAY_MAX_EV + 0.005, 0.01)
    omega_real_ha = mu + energy_rel / HA2EV
    keep_states = (
        (np.real(np.diag(source["h_ks_ha"])) - mu) * HA2EV <= 20.0 + 1.0e-9
    )
    target, _ = calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_target_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep_states,
        green_function_broadening_ev=0.2,
    )
    prediction, _ = calculate_causal_spectrum(
        omega_real_ha,
        source["omega_imag_ha"],
        source["sigma_prediction_ks_ha"],
        source["h_ks_ha"],
        source["vxc_ks_ha"],
        source["exx_ks_ha"],
        mu,
        keep_states,
        green_function_broadening_ev=0.2,
    )
    return energy_rel, target, prediction


def save_reordered_figure5() -> Path:
    original_pole_step_ev = continuation.POLE_STEP_EV
    continuation.POLE_STEP_EV = DELTA_E_EV
    dimer_energy, dimer_target, dimer_prediction = load_extended_dimer_spectrum()
    n3_archive = np.load(
        FIG05_ROOT / "data" / "spectra" / "n3_causal_shift0p2eV_valence35eV_deltaE1eV.npz"
    )
    n4_archive = np.load(
        FIG05_ROOT / "data" / "spectra" / "n4_structure4_causal_shift0p2eV_valence35eV_deltaE1eV.npz"
    )
    energy = n3_archive["omega_ev"]

    # Match the actual n3/n4 panel geometry of the original Figure 5.
    # Its spectrum axes are about 1.68 in high at a 3.35 in single-column
    # width; three equal panels therefore fit in a 5.8 in canvas.
    figure = plt.figure(figsize=(3.35, 5.8), dpi=FIGURE_DPI)
    grid = figure.add_gridspec(3, 1, hspace=0.0, height_ratios=[1.0, 1.0, 1.0])
    dimer_axis = figure.add_subplot(grid[0, 0])
    n3_axis = figure.add_subplot(grid[1, 0], sharex=dimer_axis)
    n4_axis = figure.add_subplot(grid[2, 0], sharex=dimer_axis)

    draw_spectrum(
        dimer_axis,
        dimer_energy,
        dimer_target,
        dimer_prediction,
        r"(a) $(\mathrm{H_2O})_2$",
        True,
    )
    draw_spectrum(
        n3_axis,
        energy,
        n3_archive["target"],
        n3_archive["prediction"],
        r"(b) $(\mathrm{H_2O})_3$",
        False,
    )
    draw_spectrum(
        n4_axis,
        energy,
        n4_archive["target"],
        n4_archive["prediction"],
        r"(c) $(\mathrm{H_2O})_4$",
        False,
    )

    # Keep the panels seamless, but draw tick marks on each horizontal
    # boundary.  Numeric tick labels remain only on the bottom x-axis.
    dimer_axis.tick_params(
        axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False
    )
    n3_axis.xaxis.set_ticks_position("top")
    n3_axis.tick_params(
        axis="x", which="both", top=True, bottom=False,
        labeltop=False, labelbottom=False, length=3.0, width=0.7,
        direction="in",
    )
    n4_axis.xaxis.set_ticks_position("both")
    n4_axis.tick_params(
        axis="x", which="both", top=True, bottom=True,
        labeltop=False, labelbottom=True, length=3.0, width=0.7,
        direction="out",
    )
    # ``direction`` applies to both sides of an axis.  Keep the outer
    # bottom ticks pointing down (``out``), and rotate only the top tick
    # marker so the second internal boundary also points down into n4.
    for tick in n4_axis.xaxis.get_major_ticks() + n4_axis.xaxis.get_minor_ticks():
        tick.tick2line.set_marker(3)
    n4_axis.set_xlabel(r"$\omega-\mu$ (eV)")
    n3_axis.set_ylim(0.0, 1.08 * max(n3_archive["target"].max(), n3_archive["prediction"].max()))
    n4_axis.set_ylim(0.0, 1.08 * max(n4_archive["target"].max(), n4_archive["prediction"].max()))
    dimer_axis.set_ylim(0.0, 1.08 * max(dimer_target.max(), dimer_prediction.max()))
    figure.subplots_adjust(left=0.18, right=0.975, bottom=0.075, top=0.99)

    output = OUTPUT_ROOT / "fig05_h2o_dimer_n3_n4_structure4_relmu_nogap_ticks.png"
    figure.savefig(output, dpi=FIGURE_DPI)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)
    continuation.POLE_STEP_EV = original_pole_step_ev
    return output


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    configure_style()
    figure5_output = save_reordered_figure5()
    print(figure5_output)


if __name__ == "__main__":
    main()
