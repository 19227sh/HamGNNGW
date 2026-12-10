#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from utils_min import basis_def_14_aims
from utilsaims import (
    HA2EV,
    get_chemical_potential,
    get_ks_matrix,
    get_pade_params,
    get_real_selfe,
    read_aims_state_limits,
    read_elsi_to_csc_multiple_fn,
    read_self_energy_binary,
    solve_qpe,
)


FN_FORMATS = {
    "xc": "xc_matr_spin_{ispin:d}_kpt_{ikpt:06d}.csc",
    "exx": "exact_x_matr_spin_{ispin:d}_kpt_{ikpt:06d}.csc",
    "sigc": "Sigmac_matr_spin_{ispin}_kpt_{ikpt:06d}_freq_{ifreq:03d}.csc",
    "H": "H_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
    "C": "C_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
    "S": "S_spin_{ispin:02d}_kpt_{ikpt:06d}.csc",
}


def matrix_filename(tag: str, ispin_1based: int, ikpt_1based: int, ifreq_1based: int | None = None) -> str:
    if tag == "sigc":
        if ifreq_1based is None:
            raise ValueError("ifreq is required for sigc")
        return FN_FORMATS[tag].format(ispin=ispin_1based, ikpt=ikpt_1based, ifreq=ifreq_1based)
    return FN_FORMATS[tag].format(ispin=ispin_1based, ikpt=ikpt_1based)


def graph_sort_key(key: str) -> tuple[int, int]:
    # Keys are "structure_freq_N" in the generated H2O graph files.
    left, right = key.split("_freq_")
    return int(left), int(right)


def atom_orbital_ranges(aims_dir: Path, atomic_numbers: np.ndarray) -> dict[int, tuple[int, int]]:
    orbital_to_atom: list[int] = []
    with (aims_dir / "basis-indices.out").open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("fn."):
                continue
            parts = stripped.split()
            if len(parts) >= 5:
                orbital_to_atom.append(int(parts[2]) - 1)

    ranges: dict[int, tuple[int, int]] = {}
    for atom_idx in range(len(atomic_numbers)):
        indices = [i for i, atom in enumerate(orbital_to_atom) if atom == atom_idx]
        if not indices:
            raise ValueError(f"No basis range found for atom {atom_idx}")
        ranges[atom_idx] = (min(indices), max(indices))
    return ranges


def restore_matrix_from_blocks(graph, block_rows: np.ndarray, aims_dir: Path, nao_max: int = 14) -> np.ndarray:
    atomic_numbers = np.asarray(graph.z)
    edge_index = np.asarray(graph.edge_index)
    cell_shift = np.asarray(graph.cell_shift)
    ranges = atom_orbital_ranges(aims_dir, atomic_numbers)
    n_orb = max(end for _, end in ranges.values()) + 1
    h_r: dict[str, np.ndarray] = {"[0, 0, 0]": np.zeros((n_orb, n_orb), dtype=np.complex128)}

    n_atoms = len(atomic_numbers)
    for atom_idx in range(n_atoms):
        start_i, end_i = ranges[atom_idx]
        z_i = int(atomic_numbers[atom_idx])
        orb_i = np.asarray(basis_def_14_aims[z_i], dtype=int)
        raw = np.asarray(block_rows[atom_idx]).reshape(nao_max, nao_max)
        mask = np.zeros((nao_max, nao_max), dtype=bool)
        mask[np.ix_(orb_i, orb_i)] = True
        block = raw[mask].reshape(len(orb_i), len(orb_i))
        global_i = np.arange(start_i, end_i + 1)
        if len(global_i) != len(orb_i):
            raise ValueError(f"Atom {atom_idx} basis mismatch: global={len(global_i)} mask={len(orb_i)}")
        h_r["[0, 0, 0]"][np.ix_(global_i, global_i)] = block

    for edge_idx in range(edge_index.shape[1]):
        atom_i = int(edge_index[0, edge_idx])
        atom_j = int(edge_index[1, edge_idx])
        shift = [int(x) for x in cell_shift[edge_idx]]
        key = f"[{shift[0]}, {shift[1]}, {shift[2]}]"
        if key not in h_r:
            h_r[key] = np.zeros((n_orb, n_orb), dtype=np.complex128)

        start_i, end_i = ranges[atom_i]
        start_j, end_j = ranges[atom_j]
        z_i = int(atomic_numbers[atom_i])
        z_j = int(atomic_numbers[atom_j])
        orb_i = np.asarray(basis_def_14_aims[z_i], dtype=int)
        orb_j = np.asarray(basis_def_14_aims[z_j], dtype=int)

        raw = np.asarray(block_rows[n_atoms + edge_idx]).reshape(nao_max, nao_max)
        mask = np.zeros((nao_max, nao_max), dtype=bool)
        mask[np.ix_(orb_i, orb_j)] = True
        block = raw[mask].reshape(len(orb_i), len(orb_j))
        global_i = np.arange(start_i, end_i + 1)
        global_j = np.arange(start_j, end_j + 1)
        if len(global_i) != len(orb_i) or len(global_j) != len(orb_j):
            raise ValueError(
                f"Edge {edge_idx} basis mismatch: global=({len(global_i)},{len(global_j)}) "
                f"mask=({len(orb_i)},{len(orb_j)})"
            )
        h_r[key][np.ix_(global_i, global_j)] = block

    # H2O molecule in this dataset is Gamma-only. Keep the Fourier sum explicit so
    # this script still mirrors the old reconstruct.py route.
    k_point = np.array([0.0, 0.0, 0.0])
    h_k = np.zeros_like(next(iter(h_r.values())))
    for key, mat in h_r.items():
        phase = np.exp(1j * 2.0 * np.pi * np.dot(k_point, np.array(eval(key), dtype=float)))
        h_k += mat * phase
    return h_k


def rebuild_sigma_nao(workdir: Path, graph_npz: Path, blocks: np.ndarray, structure_dir: Path) -> np.ndarray:
    graphs = np.load(graph_npz, allow_pickle=True)["graph"].item()
    keys = sorted(graphs.keys(), key=graph_sort_key)
    n_graph = len(keys)
    first = graphs[keys[0]]
    rows_per_freq = len(first.z) + np.asarray(first.edge_index).shape[1]
    expected = n_graph * rows_per_freq
    if blocks.shape[0] != expected:
        raise ValueError(f"Block row mismatch for {graph_npz}: got {blocks.shape[0]}, expected {expected}")

    matrices = []
    for i, key in enumerate(keys):
        start = i * rows_per_freq
        end = start + rows_per_freq
        matrices.append(restore_matrix_from_blocks(graphs[key], blocks[start:end], structure_dir))
    return np.asarray(matrices, dtype=np.complex128)


def load_reference_matrices(structure_dir: Path, ispin: int, ikpt: int):
    ispin_1 = ispin + 1
    ikpt_1 = ikpt + 1
    names = [
        matrix_filename("C", ispin_1, ikpt_1),
        matrix_filename("S", ispin_1, ikpt_1),
        matrix_filename("H", ispin_1, ikpt_1),
        matrix_filename("exx", ispin_1, ikpt_1),
        matrix_filename("xc", ispin_1, ikpt_1),
    ]
    mats = read_elsi_to_csc_multiple_fn(
        *names,
        fn_targz=str(structure_dir / "matrix_data"),
        verbose=False,
        concurrent=False,
    )
    if any(m is None for m in mats):
        missing = [name for name, mat in zip(names, mats) if mat is None]
        raise FileNotFoundError(f"Missing matrices in matrix_data.tar.gz: {missing}")
    eigenvec, overlap, h_nao, exx_ks, vxc_ks = mats
    lb, ub = read_aims_state_limits(str(structure_dir / "aims.out"))
    chemical_potential = get_chemical_potential(str(structure_dir / "aims.out"), unit="Ha")
    h_ks = np.conjugate(eigenvec.T) @ h_nao @ eigenvec
    h_ks = h_ks[lb:ub, lb:ub]
    return lb, ub, chemical_potential, eigenvec, overlap, h_ks, exx_ks, vxc_ks


def load_direct_sigc_ks(structure_dir: Path, omega_imag: np.ndarray, ispin: int, ikpt: int) -> np.ndarray:
    ispin_1 = ispin + 1
    ikpt_1 = ikpt + 1
    names = [matrix_filename("sigc", ispin_1, ikpt_1, i + 1) for i in range(len(omega_imag))]
    mats = read_elsi_to_csc_multiple_fn(
        *names,
        fn_targz=str(structure_dir / "matrix_data"),
        verbose=False,
        concurrent=False,
    )
    if any(m is None for m in mats):
        return np.empty((0,))
    return np.asarray(mats, dtype=np.complex128)


def write_dat(path: Path, omega_ev: np.ndarray, spec: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for x, y in zip(omega_ev, spec):
            handle.write(f"{x:14.7f} {y:20.12f}\n")


def old_thiele_spectrum(
    omega_real: np.ndarray,
    omega_imag: np.ndarray,
    sigcmats_ks: np.ndarray,
    h_ks: np.ndarray,
    vxc_ks: np.ndarray,
    exx_ks: np.ndarray,
    chemical_potential: float,
    n_params: int,
    shift_ha: float,
):
    nstates = h_ks.shape[0]
    per_state = np.zeros((len(omega_real), nstates), dtype=float)
    qp_rows = []
    for istate in range(nstates):
        sigc_iw = [mat[istate, istate] for mat in sigcmats_ks]
        omega_pars, pars = get_pade_params(omega_imag, sigc_iw, n_params)
        sigc_real = np.asarray(get_real_selfe(omega_real, omega_pars, pars, chemical_potential))
        vxc = vxc_ks[istate, istate]
        eks = h_ks[istate, istate]
        exx = exx_ks[istate, istate]
        per_state[:, istate] = np.reciprocal(
            omega_real + vxc + shift_ha * 1.0j - sigc_real - eks - exx
        ).imag
        try:
            converged, eqp, sigc_qp = solve_qpe(omega_pars, pars, chemical_potential, vxc, eks, exx)
        except Exception:
            converged, eqp, sigc_qp = False, np.nan, np.nan
        qp_rows.append(
            {
                "state": istate + 1,
                "eks_ev": float(np.real(eks) * HA2EV),
                "sigc_qp_ev": float(np.real(sigc_qp) * HA2EV) if np.isfinite(sigc_qp) else np.nan,
                "eqp_ev": float(np.real(eqp) * HA2EV) if np.isfinite(eqp) else np.nan,
                "qpe_converged": bool(converged),
            }
        )
    spec = np.sum(np.abs(per_state), axis=1) * HA2EV
    return spec, qp_rows


def ridge_fit(omega_imag: np.ndarray, sigma_iw: np.ndarray, n_params: int, lam: float, den_weight: float):
    xs = 1j * np.asarray(omega_imag, dtype=np.float64)
    ys = np.asarray(sigma_iw, dtype=np.complex128)
    n_data = len(xs)
    n_unknowns = min(max(int(n_params), 1), n_data)
    n_num = (n_unknowns + 1) // 2
    n_den = n_unknowns - n_num

    x_scale = float(np.max(np.abs(xs))) if n_data else 1.0
    y_scale = float(np.max(np.abs(ys))) if n_data else 1.0
    if x_scale < 1.0e-30:
        x_scale = 1.0
    if y_scale < 1.0e-30:
        y_scale = 1.0

    rows = np.zeros((n_data, n_unknowns), dtype=np.complex128)
    rhs = ys / y_scale
    us = xs / x_scale
    for i, (u, y) in enumerate(zip(us, rhs)):
        power = 1.0 + 0.0j
        for j in range(n_num):
            rows[i, j] = power
            power *= u
        power = u
        for j in range(n_den):
            rows[i, n_num + j] = -y * power
            power *= u

    normal = rows.conj().T @ rows
    vec = rows.conj().T @ rhs
    lam = max(float(lam), 0.0)
    den_weight = max(float(den_weight), 0.0)
    for j in range(1, n_num):
        normal[j, j] += lam * float(j * j)
    for j in range(n_den):
        power = j + 1
        normal[n_num + j, n_num + j] += lam * den_weight * float(power * power)

    try:
        theta = np.linalg.solve(normal, vec)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(rows, rhs, rcond=None)
    num = theta[:n_num]
    den = np.empty(n_den + 1, dtype=np.complex128)
    den[0] = 1.0 + 0.0j
    den[1:] = theta[n_num:]
    return num, den, x_scale, y_scale


def ridge_eval(fit, z: np.ndarray, denominator_floor: float):
    num, den, x_scale, y_scale = fit
    u = np.asarray(z, dtype=np.complex128) / x_scale
    numerator = np.polynomial.polynomial.polyval(u, num)
    denominator = np.polynomial.polynomial.polyval(u, den)
    floor = max(float(denominator_floor), 0.0)
    if floor > 0.0:
        small = np.abs(denominator) < floor
        if np.any(small):
            replacement = denominator.copy()
            replacement[small] = np.where(
                np.abs(replacement[small]) > np.finfo(float).tiny,
                replacement[small] * floor / np.abs(replacement[small]),
                floor + 0.0j,
            )
            denominator = replacement
    return y_scale * numerator / denominator


def ridge_qpe(fit, chemical_potential, vxc, eks, exx, denominator_floor, thres=1.0e-6):
    escale = 0.1
    e_qp = float(np.real(eks))
    diff = 1.0
    sigc = np.nan + 0.0j
    for _ in range(10000):
        if abs(diff) > 10.0 * thres:
            e_qp += escale * diff
        else:
            e_qp += escale * diff * 0.1
        sigc = ridge_eval(fit, np.array([e_qp - chemical_potential]), denominator_floor)[0]
        diff = float(np.real(eks) - np.real(vxc) + np.real(exx) + np.real(sigc) - e_qp)
        if abs(diff) < thres:
            return True, e_qp, float(np.real(sigc))
    return False, e_qp, float(np.real(sigc))


def ridge_spectrum(
    omega_real: np.ndarray,
    omega_imag: np.ndarray,
    sigcmats_ks: np.ndarray,
    h_ks: np.ndarray,
    vxc_ks: np.ndarray,
    exx_ks: np.ndarray,
    chemical_potential: float,
    n_params: int,
    lam: float,
    den_weight: float,
    denominator_floor: float,
    shift_ha: float,
):
    nstates = h_ks.shape[0]
    per_state = np.zeros((len(omega_real), nstates), dtype=float)
    qp_rows = []
    z_real = omega_real - chemical_potential
    for istate in range(nstates):
        sigc_iw = np.asarray(sigcmats_ks[:, istate, istate], dtype=np.complex128)
        fit = ridge_fit(omega_imag, sigc_iw, n_params, lam, den_weight)
        sigc_real = ridge_eval(fit, z_real, denominator_floor)
        vxc = vxc_ks[istate, istate]
        eks = h_ks[istate, istate]
        exx = exx_ks[istate, istate]
        per_state[:, istate] = np.reciprocal(
            omega_real + vxc + shift_ha * 1.0j - sigc_real - eks - exx
        ).imag
        converged, eqp, sigc_qp = ridge_qpe(fit, chemical_potential, vxc, eks, exx, denominator_floor)
        qp_rows.append(
            {
                "state": istate + 1,
                "eks_ev": float(np.real(eks) * HA2EV),
                "sigc_qp_ev": float(np.real(sigc_qp) * HA2EV),
                "eqp_ev": float(np.real(eqp) * HA2EV),
                "qpe_converged": bool(converged),
            }
        )
    spec = np.sum(np.abs(per_state), axis=1) * HA2EV
    return spec, qp_rows


def summarize_curve(omega_ev: np.ndarray, spec: np.ndarray) -> dict[str, float]:
    idx = int(np.nanargmax(spec))
    return {
        "max": float(spec[idx]),
        "argmax_ev": float(omega_ev[idx]),
        "integral": float(np.trapz(spec, omega_ev)),
    }


def plot_compare(path: Path, omega_ev: np.ndarray, curves: dict[str, np.ndarray], title: str) -> None:
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(9.0, 6.0), dpi=140)
    styles = {
        "target old Thiele": ("tab:blue", "--", 1.5, 0.75),
        "pred old Thiele": ("tab:orange", "--", 1.5, 0.75),
        "target ridge": ("tab:blue", "-", 2.0, 0.95),
        "pred ridge": ("tab:orange", "-", 2.0, 0.95),
    }
    for label, spec in curves.items():
        color, ls, lw, alpha = styles[label]
        ax.plot(omega_ev, spec, color=color, ls=ls, lw=lw, alpha=alpha, label=label)
    ax.axvline(float(np.mean(omega_ev)) if False else 0.0, color="none")
    ax.set_xlabel("Energy [eV]")
    ax.set_ylabel("Spectral function [Ha^-1]")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.set_xlim(float(omega_ev.min()), float(omega_ev.max()))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_target_pred(path: Path, omega_ev: np.ndarray, curves: dict[str, np.ndarray], title: str) -> None:
    if plt is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=140, sharex=True)
    panels = [
        ("old Thiele", "target old Thiele", "pred old Thiele"),
        ("ridge", "target ridge", "pred ridge"),
    ]
    for ax, (subtitle, target_key, pred_key) in zip(axes, panels):
        ax.plot(omega_ev, curves[target_key], color="tab:blue", lw=1.8, label="target")
        ax.plot(omega_ev, curves[pred_key], color="tab:orange", lw=1.8, label="pred")
        ax.set_title(subtitle)
        ax.set_xlabel("Energy [eV]")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Spectral function [Ha^-1]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path("."))
    parser.add_argument("--structure", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0)
    parser.add_argument("--kpt", type=int, default=0)
    parser.add_argument("--nac", type=int, default=16)
    parser.add_argument("--res", type=float, default=0.01, help="Real-frequency resolution in eV")
    parser.add_argument("--shift-ha", type=float, default=0.05)
    parser.add_argument("--den-weight", type=float, default=10.0)
    parser.add_argument("--den-floor", type=float, default=1.0e-12)
    parser.add_argument("--ridge-lambdas", type=float, nargs="+", default=[0.0, 1.0e-10])
    args = parser.parse_args()

    workdir = args.workdir.resolve()
    structure_dir = workdir / "test" / f"structure_{args.structure}"
    outdir = workdir / "same_source_ac"
    outdir.mkdir(exist_ok=True)

    real_target = np.load(workdir / "real" / "version_0" / "target_hamiltonian.npy")
    real_pred = np.load(workdir / "real" / "version_0" / "prediction_hamiltonian.npy")
    imag_target = np.load(workdir / "imag" / "version_0" / "target_hamiltonian.npy")
    imag_pred = np.load(workdir / "imag" / "version_0" / "prediction_hamiltonian.npy")
    target_blocks = real_target.astype(np.float64) + 1.0j * imag_target.astype(np.float64)
    pred_blocks = real_pred.astype(np.float64) + 1.0j * imag_pred.astype(np.float64)
    np.save(workdir / "target_hamiltonian.npy", target_blocks)
    np.save(workdir / "prediction_hamiltonian.npy", pred_blocks)

    omega_imag = read_self_energy_binary(str(structure_dir / "self_energy_grid.dat"))
    np.save(workdir / f"omega_imag_str{args.structure}.npy", omega_imag)

    target_nao = rebuild_sigma_nao(workdir, workdir / "graph_data_real_str0.npz", target_blocks, structure_dir)
    pred_nao = rebuild_sigma_nao(workdir, workdir / "graph_data_real_str0.npz", pred_blocks, structure_dir)
    np.save(workdir / f"self_energy_k_str{args.structure}_target.npy", target_nao)
    np.save(workdir / f"self_energy_k_str{args.structure}_pred.npy", pred_nao)

    lb, ub, mu, eigenvec, overlap, h_ks, exx_ks, vxc_ks = load_reference_matrices(
        structure_dir, args.spin, args.kpt
    )
    target_ks = np.asarray([get_ks_matrix(eigenvec, mat) for mat in target_nao])
    pred_ks = np.asarray([get_ks_matrix(eigenvec, mat) for mat in pred_nao])
    np.save(workdir / f"self_energy_k_str{args.structure}_ks_target.npy", target_ks)
    np.save(workdir / f"self_energy_k_str{args.structure}_ks_pred.npy", pred_ks)

    direct_ks = load_direct_sigc_ks(structure_dir, omega_imag, args.spin, args.kpt)
    direct_compare = {}
    if direct_ks.size:
        direct_compare = {
            "target_vs_direct_ks_mae": float(np.mean(np.abs(target_ks - direct_ks))),
            "target_vs_direct_ks_max": float(np.max(np.abs(target_ks - direct_ks))),
            "pred_vs_direct_ks_mae": float(np.mean(np.abs(pred_ks - direct_ks))),
            "pred_vs_direct_ks_max": float(np.max(np.abs(pred_ks - direct_ks))),
        }

    elow = mu - 20.0 / HA2EV
    eup = mu + 20.0 / HA2EV
    omega_real = np.arange(elow, eup, args.res / HA2EV)
    omega_ev = omega_real * HA2EV

    old_target, old_target_qp = old_thiele_spectrum(
        omega_real, omega_imag, target_ks, h_ks, vxc_ks, exx_ks, mu, args.nac, args.shift_ha
    )
    old_pred, old_pred_qp = old_thiele_spectrum(
        omega_real, omega_imag, pred_ks, h_ks, vxc_ks, exx_ks, mu, args.nac, args.shift_ha
    )
    write_dat(outdir / f"specfunc_str{args.structure}_old_thiele_target.dat", omega_ev, old_target)
    write_dat(outdir / f"specfunc_str{args.structure}_old_thiele_pred.dat", omega_ev, old_pred)

    summary = {
        "workdir": str(workdir),
        "structure": args.structure,
        "checkpoint_outputs": {
            "real_mae": float(np.mean(np.abs(real_pred - real_target))),
            "imag_mae": float(np.mean(np.abs(imag_pred - imag_target))),
            "complex_block_mae": float(np.mean(np.abs(pred_blocks - target_blocks))),
            "target_hamiltonian_shape": list(target_blocks.shape),
            "prediction_hamiltonian_shape": list(pred_blocks.shape),
        },
        "direct_compare": direct_compare,
        "spectra": {
            "old_thiele_target": summarize_curve(omega_ev, old_target),
            "old_thiele_pred": summarize_curve(omega_ev, old_pred),
        },
        "qp": {
            "old_thiele_target": old_target_qp,
            "old_thiele_pred": old_pred_qp,
        },
        "files": {},
    }

    for lam in args.ridge_lambdas:
        ridge_target, ridge_target_qp = ridge_spectrum(
            omega_real,
            omega_imag,
            target_ks,
            h_ks,
            vxc_ks,
            exx_ks,
            mu,
            args.nac,
            lam,
            args.den_weight,
            args.den_floor,
            args.shift_ha,
        )
        ridge_pred, ridge_pred_qp = ridge_spectrum(
            omega_real,
            omega_imag,
            pred_ks,
            h_ks,
            vxc_ks,
            exx_ks,
            mu,
            args.nac,
            lam,
            args.den_weight,
            args.den_floor,
            args.shift_ha,
        )
        lam_tag = f"l{lam:g}".replace("+", "")
        write_dat(outdir / f"specfunc_str{args.structure}_ridge_{lam_tag}_target.dat", omega_ev, ridge_target)
        write_dat(outdir / f"specfunc_str{args.structure}_ridge_{lam_tag}_pred.dat", omega_ev, ridge_pred)
        curves = {
            "target old Thiele": old_target,
            "pred old Thiele": old_pred,
            "target ridge": ridge_target,
            "pred ridge": ridge_pred,
        }
        png = outdir / f"specfunc_str{args.structure}_same_source_old_vs_ridge_{lam_tag}.png"
        panel_png = outdir / f"specfunc_str{args.structure}_same_source_panels_{lam_tag}.png"
        plot_compare(
            png,
            omega_ev,
            curves,
            f"same-source AC comparison, ridge lambda={lam:g}",
        )
        plot_target_pred(
            panel_png,
            omega_ev,
            curves,
            f"same-source target/pred comparison, ridge lambda={lam:g}",
        )
        summary["spectra"][f"ridge_{lam_tag}_target"] = summarize_curve(omega_ev, ridge_target)
        summary["spectra"][f"ridge_{lam_tag}_pred"] = summarize_curve(omega_ev, ridge_pred)
        summary["spectra"][f"ridge_{lam_tag}_target_vs_old_max_absdiff"] = float(
            np.max(np.abs(ridge_target - old_target))
        )
        summary["spectra"][f"ridge_{lam_tag}_pred_vs_old_max_absdiff"] = float(
            np.max(np.abs(ridge_pred - old_pred))
        )
        summary["qp"][f"ridge_{lam_tag}_target"] = ridge_target_qp
        summary["qp"][f"ridge_{lam_tag}_pred"] = ridge_pred_qp
        summary["files"][f"compare_{lam_tag}"] = str(png)
        summary["files"][f"panels_{lam_tag}"] = str(panel_png)

    summary_path = outdir / "same_source_ac_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
