#!/usr/bin/env python3
"""Regenerate Figure 7 with A2 in the original Frequency-conditioned slot."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
A2_DATA = ROOT / "data" / "a2_frequency_matrices_20260929"
FIG7_DATA = ROOT / "data" / "reference_ac_compare4"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
SCRIPT = Path(__file__).with_name("static_reader.py")
CAUSAL = Path(__file__).with_name("causal_nonnegative.py")
OUTPUT_STEM = OUT / "figure7_causal_nonnegative_spectral_fit"
SIDS = range(1, 5)
PANEL_TITLES = {
    1: r"(a) $(\mathrm{CH_3})_2\mathrm{CHOH}$",
    2: r"(b) $\mathrm{CH_3CH_2CHO}$",
    3: r"(c) $\mathrm{CH_3CH_2CH_2OH}$",
    4: r"(d) $\mathrm{CH_3CH_2OCH_3}$",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


calc = load_module("figure7_static_reader", SCRIPT)
causal = load_module("figure7_causal_nonnegative", CAUSAL)
manifest = json.loads((A2_DATA / "target_manifest.json").read_text())

SHIFT_EV = 0.2
calc.SHIFT_HA = SHIFT_EV / calc.HA2EV
causal.SELF_ENERGY_BROADENING_EV = 0.5
causal.GREEN_BROADENING_EV = SHIFT_EV

BASIS = {1: np.array([0, 1, 3, 4, 5]), 6: np.arange(14), 8: np.arange(14)}


def atom_ranges(basis_file: Path, n_atoms: int) -> dict[int, tuple[int, int]]:
    orbital_atoms: list[int] = []
    for line in basis_file.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 5 and not parts[0].startswith("fn."):
            orbital_atoms.append(int(parts[2]) - 1)
    return {
        atom: (
            min(index for index, value in enumerate(orbital_atoms) if value == atom),
            max(index for index, value in enumerate(orbital_atoms) if value == atom),
        )
        for atom in range(n_atoms)
    }


def restore(
    graph: dict[str, np.ndarray], rows: np.ndarray, basis_file: Path
) -> np.ndarray:
    """Restore padded A2 atom-pair blocks to the global orbital matrix."""

    z = np.asarray(graph["z"], dtype=int)
    edge_index = np.asarray(graph["edge_index"], dtype=int)
    cell_shift = np.asarray(graph["cell_shift"], dtype=int)
    ranges = atom_ranges(basis_file, len(z))
    n_basis = max(upper for _, upper in ranges.values()) + 1
    blocks = {"[0, 0, 0]": np.zeros((n_basis, n_basis), dtype=complex)}

    def local_basis(atom: int) -> np.ndarray:
        selected = BASIS[int(z[atom])]
        start, end = ranges[atom]
        return selected if len(selected) == end - start + 1 else np.arange(14)

    for atom, (start, end) in ranges.items():
        selected = local_basis(atom)
        raw = np.asarray(rows[atom]).reshape(14, 14)
        blocks["[0, 0, 0]"][
            np.ix_(np.arange(start, end + 1), np.arange(start, end + 1))
        ] = raw[np.ix_(selected, selected)]

    for edge, (source, target) in enumerate(edge_index.T):
        key = f"[{cell_shift[edge, 0]}, {cell_shift[edge, 1]}, {cell_shift[edge, 2]}]"
        blocks.setdefault(key, np.zeros((n_basis, n_basis), dtype=complex))
        source_basis = local_basis(int(source))
        target_basis = local_basis(int(target))
        source_start, source_end = ranges[int(source)]
        target_start, target_end = ranges[int(target)]
        raw = np.asarray(rows[len(z) + edge]).reshape(14, 14)
        blocks[key][
            np.ix_(
                np.arange(source_start, source_end + 1),
                np.arange(target_start, target_end + 1),
            )
        ] = raw[np.ix_(source_basis, target_basis)]
    return sum(blocks.values())


def main() -> int:
    curves: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    rows: list[dict[str, object]] = []
    alignment_errors: dict[str, float] = {}

    for sid in SIDS:
        structure_dir = FIG7_DATA / "structures" / f"structure_{sid}"
        lb, ub, mu, h, vxc, exx = calc.load_static_matrices(structure_dir)
        eigenvectors = calc.read_elsi_from_archive(
            structure_dir / "matrix_data.tar.gz", "C_spin_01_kpt_000001.csc"
        )
        omega_imag = calc.read_self_energy_grid(
            structure_dir / "self_energy_grid.dat"
        )
        omega_real, energy = calc.make_frequency_grid()
        keep, _ = calc.state_mask(h, mu)

        # A2 is deliberately assigned to the legacy frequency_conditioned key.
        # The old single-frequency-conditioned array is not loaded or plotted.
        target_nao = np.load(FIG7_DATA / f"sigmats_str{sid}.npy").squeeze(0)
        fixed_nao = np.load(
            FIG7_DATA / f"self_energy_k_str{sid}_tot.npy"
        ).squeeze(0)
        graph = manifest[str(sid)]
        graph = {
            key: np.asarray(graph[key])
            for key in ("z", "edge_index", "cell_shift")
        }
        basis_file = structure_dir / "basis-indices.out"
        prediction_real = np.load(
            A2_DATA / f"structure_{sid}_prediction_real_blocks.npy"
        )
        prediction_imag = np.load(
            A2_DATA / f"structure_{sid}_prediction_imag_blocks.npy"
        )
        target_real = np.load(A2_DATA / f"structure_{sid}_target_real_blocks.npy")
        target_imag = np.load(A2_DATA / f"structure_{sid}_target_imag_blocks.npy")
        a2_nao = np.asarray(
            [
                restore(
                    graph,
                    prediction_real[f] + 1j * prediction_imag[f],
                    basis_file,
                )
                for f in range(32)
            ]
        )
        a2_target_nao = np.asarray(
            [
                restore(graph, target_real[f] + 1j * target_imag[f], basis_file)
                for f in range(32)
            ]
        )

        arrays = {
            "target": target_nao,
            "frequency_conditioned": a2_nao,
            "fixed_frequency": fixed_nao,
        }
        sigma_ks = {
            label: np.asarray(
                [
                    np.conjugate(eigenvectors.T) @ matrix @ eigenvectors
                    for matrix in array
                ]
            )
            for label, array in arrays.items()
        }
        a2_target_ks = np.asarray(
            [
                np.conjugate(eigenvectors.T) @ matrix @ eigenvectors
                for matrix in a2_target_nao
            ]
        )
        diag = {
            label: np.asarray([np.diag(matrix) for matrix in values])
            for label, values in sigma_ks.items()
        }
        diag_target = np.asarray([np.diag(matrix) for matrix in a2_target_ks])
        raw = {
            label: values[:, keep] * calc.HA2EV
            for label, values in diag.items()
        }
        raw_target = diag_target[:, keep] * calc.HA2EV

        poles = causal.support_grid(-500, 800)
        z_real = (omega_real - mu) * calc.HA2EV
        fits = {
            label: causal.fit_label(
                omega_imag * calc.HA2EV,
                values,
                z_real,
                poles,
                1.0e-4,
            )
            for label, values in raw.items()
        }
        spectra = {
            label: causal.spectrum_from_sigma(
                calc,
                {"omega_real": omega_real, "vxc": vxc, "h_ks": h, "exx": exx},
                fits[label]["real_axis_ev"],
                np.flatnonzero(keep),
            )[0]
            for label in fits
        }
        target_fit = causal.fit_label(
            omega_imag * calc.HA2EV,
            raw_target,
            z_real,
            poles,
            1.0e-4,
        )
        target_from_a2 = causal.spectrum_from_sigma(
            calc,
            {"omega_real": omega_real, "vxc": vxc, "h_ks": h, "exx": exx},
            target_fit["real_axis_ev"],
            np.flatnonzero(keep),
        )[0]
        alignment_error = float(
            np.mean(np.abs(target_from_a2 - spectra["target"]))
        )
        alignment_errors[str(sid)] = alignment_error

        curves[sid] = (energy, spectra)
        rows.extend(
            [
                {
                    "structure": sid,
                    "method": "frequency_conditioned_target_alignment",
                    "mae_vs_target": alignment_error,
                    "peak_eV": float(energy[np.argmax(target_from_a2)]),
                    "negative_fraction": float(
                        np.mean(target_from_a2 < -1.0e-10)
                    ),
                },
                *[
                    {
                        "structure": sid,
                        "method": label,
                        "mae_vs_target": float(
                            np.mean(np.abs(values - spectra["target"]))
                        ),
                        "peak_eV": float(energy[np.argmax(values)]),
                        "negative_fraction": float(
                            np.mean(values < -1.0e-10)
                        ),
                    }
                    for label, values in spectra.items()
                ],
            ]
        )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 4.8), dpi=300, sharex=True, sharey=True
    )
    colors = {
        "target": "#7ACCB5",
        "frequency_conditioned": "#f58518",
        "fixed_frequency": "#4c78a8",
    }
    labels = {
        "target": r"$GW$ target",
        "frequency_conditioned": "Frequency-conditioned",
        "fixed_frequency": "Fixed-frequency",
    }
    for axis, sid in zip(axes.flat, SIDS):
        energy, spectra = curves[sid]
        for label in ("target", "frequency_conditioned", "fixed_frequency"):
            axis.plot(
                energy,
                spectra[label],
                color=colors[label],
                lw=2.0 if label == "target" else 1.0,
                ls="--" if label == "fixed_frequency" else "-",
                label=labels[label],
            )
        axis.set_xlim(-35, 35)
        axis.text(
            0.02,
            0.985,
            PANEL_TITLES[sid],
            transform=axis.transAxes,
            va="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.8,
                "pad": 1.5,
            },
        )
        axis.grid(False)
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$A(\omega-\mu)$ (eV$^{-1}$)")
    for axis in axes[1, :]:
        axis.set_xlabel(r"$\omega-\mu$ (eV)")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.1,
        right=0.98,
        bottom=0.1,
        top=0.88,
        wspace=0,
        hspace=0,
    )
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    plt.close(fig)

    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "method": "causal nonnegative spectral representation",
        "frequency_conditioned_source": "A2",
        "plotted_models": [
            r"$GW$ target",
            "Frequency-conditioned",
            "Fixed-frequency",
        ],
        "parameters": {
            "support_eV": [-500, 800],
            "pole_step_eV": 4,
            "alpha": 1.0e-4,
            "gamma_eV": 0.5,
            "eta_eV": SHIFT_EV,
        },
        "display_energy_coordinate": "omega - chemical potential (eV)",
        "frequency_conditioned_target_alignment_mae_by_structure": alignment_errors,
        "metrics": rows,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(OUTPUT_STEM.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
