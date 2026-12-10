"""Refresh QM9 frontier statistics from available local inputs, retaining 10 archived fixed errors.

The manuscript's grid-normalized alpha=0.01 is used without altering its definition:
alpha*||(D2/dE**2) R||**2 = (alpha/dE**4)*||D2 R||**2.
The sparse solver therefore receives unscaled-alpha=100 at dE=0.1 eV.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
FIGROOT = ROOT.parent
PROJECT = FIGROOT.parent
SOURCE = ROOT / "scripts" / "plot_figure6_causal_frontier_with_a2.py"
SOLVER_SOURCE = FIGROOT / "fig07_qm9_structural_formula_spectra" / "preview_deltaE0p1_alpha10_poles_m365_p300"
DELTA = .1
NORMALIZED_ALPHA = .01
RAW_ALPHA = NORMALIZED_ALPHA / DELTA**4
POLES = np.linspace(-365., 300., 6651)
LABELS = ("target", "frequency_conditioned", "fixed_frequency")
METRICS = ("homo", "lumo", "gap")


def load_original():
    spec = importlib.util.spec_from_file_location("original_figure6", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve_one(args):
    sys.path.insert(0, str(SOLVER_SOURCE))
    import generate_fig07_alpha10_preview as helper
    helper.ALPHA = RAW_ALPHA
    return helper.solve_state(args)


def native_frontier(path, lower, upper):
    rows = []
    active = False
    for line in path.read_text(errors="ignore").splitlines():
        if "GW quasi-particle energy levels" in line:
            active = True
            continue
        p = line.split()
        if active and len(p) >= 7 and p[0].isdigit():
            state, occ, qp = int(p[0])-1, float(p[1]), float(p[-1])
            if lower <= state < upper:
                rows.append((state, occ, qp))
        if rows and "Valence band maximum" in line:
            break
    first = next(i for i, (_, occ, _) in enumerate(rows) if occ <= 1e-6)
    return np.array([rows[first-1][2], rows[first][2]])


def iterate_qp(residues, mu_ev, ks_ev, static_ev):
    energy = float(ks_ev)
    for iteration in range(1, 10001):
        sigma = np.sum(residues / (energy-mu_ev+.5j-POLES))
        residual = float(static_ev + sigma.real - energy)
        energy += (.1 if abs(residual) > 2.72e-4 else .01) * residual
        if abs(residual) < 2.72e-5:
            final_sigma = np.sum(residues / (energy-mu_ev+.5j-POLES))
            final_residual = float(static_ev + final_sigma.real - energy)
            assert abs(final_residual) < 2.72e-5
            return float(energy), iteration, final_residual
    raise RuntimeError("QP iteration did not converge")


def prepare_inputs(original):
    inputs = {}
    source_files = set()
    reference = {int(row["structure_id"]): row for row in csv.DictReader(original.REFERENCE.open(encoding="utf-8"))}
    for sid, gid in zip(original.SIDS, original.GIDS):
        cache = OUT / "inputs" / f"structure_{sid}.npz"
        if cache.exists():
            with np.load(cache) as data:
                inputs[sid] = {k: data[k] for k in data.files}
            continue
        structure = original.STATIC / f"structure_{gid}"
        layout_file = original.A2_DATA / f"layout_{gid}.npz"
        with np.load(layout_file) as d:
            graph = {k: d[k] for k in d.files}
        source_files.add(layout_file)
        lower, upper = original.utils.read_aims_state_limits(structure / "job.log")
        mu = original.utils.get_chemical_potential(structure / "job.log", unit="ha")
        omega = original.utils.read_self_energy_binary(structure / "self_energy_grid.dat") * original.HA2EV
        assert len(omega) == 32
        c = original.read_csc(structure / "matrix_data" / "C_spin_01_kpt_000001.csc")
        h = original.read_csc(structure / "matrix_data" / "H_spin_01_kpt_000001.csc")
        h = (c.conj().T @ h @ c)[lower:upper, lower:upper]
        exx = original.read_csc(structure / "matrix_data" / "exact_x_matr_spin_1_kpt_000001.csc")[lower:upper, lower:upper]
        vxc = original.read_csc(structure / "matrix_data" / "xc_matr_spin_1_kpt_000001.csc")[lower:upper, lower:upper]
        indices = np.array(original.frontier_indices(structure / "job.log", lower, upper))
        assert np.all(indices >= 0) and np.all(indices < upper-lower)
        frontier_c = c[:, lower+indices]
        native = native_frontier(structure / "job.log", lower, upper)
        if sid in reference:
            np.testing.assert_allclose(native, [float(reference[sid][f"{m}_table_qp_ev"]) for m in ("homo", "lumo")], atol=1e-8)
        data = {
            "omega_ev": omega, "mu_ev": np.array(mu*original.HA2EV),
            "ks_ev": np.diag(h)[indices].real*original.HA2EV,
            "static_ev": (np.diag(h)[indices]-np.diag(vxc)[indices]+np.diag(exx)[indices]).real*original.HA2EV,
            "native_qp_ev": native, "frontier_indices": indices,
        }
        for label in LABELS:
            if label == "fixed_frequency" and sid not in original.ADDED_SIDS:
                continue
            directory = original.FIXED_DATA if label == "fixed_frequency" else original.A2_DATA
            key = "target" if label == "target" else "prediction"
            real_path = directory / f"structure_{sid}_{key}_real_blocks.npy"
            imag_path = directory / f"structure_{sid}_{key}_imag_blocks.npy"
            real = np.load(real_path)
            imag = np.load(imag_path)
            source_files.update([real_path, imag_path])
            assert len(real) == len(imag) == 32
            sigma = []
            for f in range(32):
                a = original.restore(graph, real[f]+1j*imag[f], structure / "basis-indices.out")
                diagonal = np.sum(frontier_c.conj() * (a @ frontier_c), axis=0)
                if f == 0:
                    full = c.conj().T @ a @ c
                    np.testing.assert_allclose(diagonal, np.diag(full)[lower+indices], rtol=1e-10, atol=1e-11)
                sigma.append(diagonal)
            data[f"sigma_{label}_ev"] = np.asarray(sigma) * original.HA2EV
        np.savez_compressed(cache, **data)
        inputs[sid] = data
        print(f"Prepared structure {sid}: 32 frequencies, HOMO/LUMO", flush=True)
    if source_files:
        (OUT / "input_sources.json").write_text(json.dumps([
            {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(source_files)
        ], indent=2), encoding="utf-8")
    return inputs, reference


def main():
    for folder in ("inputs", "state_cache", "before_update"):
        (OUT / folder).mkdir(exist_ok=True)
    for p in [PROJECT / "main_clean.tex", PROJECT / "main_clean.pdf",
              FIGROOT / "article_new_figures" / "figure6_causal_frontier_errors.pdf",
              FIGROOT / "article_new_figures" / "figure6_causal_frontier_errors.png"]:
        dest = OUT / "before_update" / p.name
        if p.exists() and not dest.exists():
            shutil.copy2(p, dest)
    original = load_original()
    with threadpool_limits(limits=2):
        inputs, reference = prepare_inputs(original)
    jobs = {}
    for sid, data in inputs.items():
        for label in LABELS:
            if f"sigma_{label}_ev" not in data:
                continue
            for i, metric in enumerate(("homo", "lumo")):
                cache = OUT / "state_cache" / f"structure_{sid}_{label}_{metric}.npz"
                jobs[(sid,label,metric)] = (data["omega_ev"], data[f"sigma_{label}_ev"][:,i], str(cache))
    solutions = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(solve_one,args):key for key,args in jobs.items()}
        for count, future in enumerate(as_completed(futures),1):
            key = futures[future]
            solutions[key] = future.result()
            print(f"Solved {count}/{len(jobs)}: {key}, KKT={solutions[key][1]['solver_kkt_residual']:.2g}", flush=True)
    rows = []
    detail = []
    for sid, data in inputs.items():
        qp = {}
        for label in LABELS:
            if f"sigma_{label}_ev" not in data:
                continue
            qp[label] = {}
            for i, metric in enumerate(("homo", "lumo")):
                residue, diagnostic = solutions[(sid,label,metric)]
                energy, iterations, residual = iterate_qp(residue,float(data["mu_ev"]),data["ks_ev"][i],data["static_ev"][i])
                qp[label][metric] = energy
                detail.append({"structure":sid,"model":label,"metric":metric,"energy_ev":energy,
                               "iterations":iterations,"fixed_point_residual_ev":residual,"fit_diagnostics":diagnostic})
            qp[label]["gap"] = qp[label]["lumo"] - qp[label]["homo"]
        row = {"structure_id":sid}
        native = {"homo":float(data["native_qp_ev"][0]),"lumo":float(data["native_qp_ev"][1]),"gap":float(np.diff(data["native_qp_ev"])[0])}
        for metric in METRICS:
            row[f"{metric}_frequency_conditioned_abs_error_ev"] = abs(qp["frequency_conditioned"][metric]-qp["target"][metric])
            row[f"{metric}_fixed_frequency_abs_error_ev"] = (abs(qp["fixed_frequency"][metric]-qp["target"][metric])
                if "fixed_frequency" in qp else float(reference[sid][f"{metric}_fixed_frequency_abs_error_ev"]))
            row[f"{metric}_target_vs_native_abs_error_ev"] = abs(qp["target"][metric]-native[metric])
            row[f"{metric}_target_qp_ev"] = qp["target"][metric]
            row[f"{metric}_frequency_conditioned_qp_ev"] = qp["frequency_conditioned"][metric]
            row[f"{metric}_native_qp_ev"] = native[metric]
            row[f"{metric}_fixed_frequency_qp_ev"] = qp.get("fixed_frequency",{}).get(metric,"")
        row["fixed_frequency_source"] = "recomputed_d0p1" if "fixed_frequency" in qp else "archived_original_error"
        rows.append(row)
    methods = ("frequency_conditioned","fixed_frequency")
    means = {metric:{method:float(np.mean([row[f"{metric}_{method}_abs_error_ev"] for row in rows])) for method in methods} for metric in METRICS}
    wins = {metric:int(sum(row[f"{metric}_frequency_conditioned_abs_error_ev"] < row[f"{metric}_fixed_frequency_abs_error_ev"] for row in rows)) for metric in METRICS}
    wins["mean_three"] = int(sum(np.mean([row[f"{metric}_frequency_conditioned_abs_error_ev"] for metric in METRICS]) < np.mean([row[f"{metric}_fixed_frequency_abs_error_ev"] for metric in METRICS]) for row in rows))
    accuracy_floor = {metric:float(np.mean([row[f"{metric}_target_vs_native_abs_error_ev"] for row in rows])) for metric in METRICS}
    summary = {
        "structures":original.SIDS,"means_ev":means,"frequency_conditioned_smaller_error_count":wins,
        "target_continuation_vs_native_mae_ev":accuracy_floor,
        "parameters":{"support_eV":[-365,300],"pole_step_eV":DELTA,"pole_count":len(POLES),
                      "normalized_alpha":NORMALIZED_ALPHA,"equivalent_unscaled_alpha":RAW_ALPHA,
                      "real_weight":1.,"imag_weight":.5,"self_energy_broadening_eV":.5,"frequency_count":32},
        "fixed_frequency_recomputed_structures":sorted(original.ADDED_SIDS),
        "fixed_frequency_archived_error_structures":sorted(set(original.SIDS)-original.ADDED_SIDS),
        "provenance_note":"Fixed-frequency aggregate combines 5 newly recomputed errors with the 10 original archived errors, as requested; it is not a uniform-grid recomputation of 15 fixed-frequency predictions.",
        "native_qp_source":"GW quasi-particle energy table in each local job.log (4 decimal places), cross-checked against the archived native reference for the original 10 structures",
        "max_fit_kkt":max(d['fit_diagnostics']['solver_kkt_residual'] for d in detail),
        "all_qp_converged":True,
    }
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"qp_and_fit_details.json").write_text(json.dumps(detail,indent=2),encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
    method = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    start = next(i for i,n in enumerate(method.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=="plt.rcParams.update")
    end = next(i for i in range(start,len(method.body)) if isinstance(method.body[i],ast.Expr) and isinstance(method.body[i].value,ast.Call) and ast.unparse(method.body[i].value.func)=="plt.close")
    namespace = dict(plt=plt,np=np,metrics=METRICS,methods=methods,rows=rows,means=means,
                     colors={"frequency_conditioned":"#f58518","fixed_frequency":"#4c78a8"},
                     method_labels={"frequency_conditioned":"Frequency-conditioned","fixed_frequency":"Fixed-frequency"},
                     OUTPUT_STEM=OUT/"figure6_causal_frontier_errors")
    exec(compile(ast.fix_missing_locations(ast.Module(body=method.body[start:end+1],type_ignores=[])),str(SOURCE),"exec"),namespace)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
