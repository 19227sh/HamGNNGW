#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parallel graph regeneration for H2O self-energy data with KS eigenvectors.

This wrapper keeps the original test_se_w.py conversion logic, but parallelizes
over structures.  The per-structure matrix tarballs are read sequentially inside
each worker to avoid nested process pools oversubscribing a Slurm node.
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

import natsort
import numpy as np
import torch
import yaml


OUTPUT_FILES = (
    "graph_data.npz",
    "graph_data_se_w_real.npz",
    "graph_data_se_w_imag.npz",
)


def _resolve_path(path: str, base_dir: Path) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else (base_dir / raw).resolve()


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as handle:
        return yaml.load(handle, yaml.SafeLoader)


def _backup_existing(output_dir: Path, tag: str) -> Path | None:
    existing = [output_dir / name for name in OUTPUT_FILES if (output_dir / name).exists()]
    if not existing:
        return None

    backup_dir = output_dir / f"graph_npz_backup_before_ks_eigenvectors_{tag}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for src in existing:
        dst = backup_dir / src.name
        src.rename(dst)
        print(f"[backup] {src} -> {dst}", flush=True)
    return backup_dir


def _install_sequential_matrix_reader(module: Any) -> None:
    """Disable the inner ProcessPoolExecutor used by utilsaims.

    We already parallelize over structures.  Letting every structure spawn an
    additional os.cpu_count() workers would create thousands of processes on a
    96-core node, which is slower and much less stable.
    """

    original_reader = module.read_elsi_to_csc_multiple_fn

    def limited_reader(*fns: str, **kwargs: Any) -> list[Any]:
        kwargs["concurrent"] = False
        kwargs["verbose"] = False
        return original_reader(*fns, **kwargs)

    module.read_elsi_to_csc_multiple_fn = limited_reader


def _process_one_structure(args: tuple[int, str, dict[str, Any], str]) -> tuple[int, str, bool, Any, str]:
    idx, calc_dir, config, log_dir = args
    log_path = Path(log_dir) / f"structure_{idx:04d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            import test_se_w

            _install_sequential_matrix_reader(test_se_w)
            graph = test_se_w.process_aims_directory_for_hamgnn(calc_dir, config)
            if graph is None:
                return idx, calc_dir, False, None, "returned None"
            if not hasattr(graph, "ks_eigenvectors"):
                return idx, calc_dir, False, None, "missing ks_eigenvectors"
            return idx, calc_dir, True, graph, f"ks_eigenvectors={tuple(graph.ks_eigenvectors.shape)}"
        except Exception as exc:  # pragma: no cover - diagnostic path for batch jobs
            traceback.print_exc()
            return idx, calc_dir, False, None, f"{type(exc).__name__}: {exc}"


def _make_frequency_graph(original_data: Any, w_num: int, data_type: str) -> Any:
    new_data = copy.deepcopy(original_data)

    if data_type == "real":
        new_data.self_energy = original_data.self_energy[w_num].real.clone()
        new_data.SEon = original_data.SEon[w_num].real.clone()
        new_data.SEoff = original_data.SEoff[w_num].real.clone()
    elif data_type == "imag":
        new_data.self_energy = original_data.self_energy[w_num].imag.clone()
        new_data.SEon = original_data.SEon[w_num].imag.clone()
        new_data.SEoff = original_data.SEoff[w_num].imag.clone()
    else:
        raise ValueError(f"unknown data_type={data_type!r}")

    new_data.w = torch.FloatTensor([original_data.omega_imag[w_num].item()])
    # Hon/Hoff retain the static Hamiltonian; frequency-dependent labels use SEon/SEoff.
    # Older source graphs may carry duplicate aliases; remove them from generated graphs.
    for attr in ("Hon0", "Hoff0"):
        if hasattr(new_data, attr):
            delattr(new_data, attr)
    new_data.data_type = data_type
    new_data.freq_index = w_num

    new_data.hamiltonian = torch.cat([new_data.Hon, new_data.Hoff], dim=0)
    for attr in ("omega_imag",):
        if hasattr(new_data, attr):
            delattr(new_data, attr)
    return new_data


def _split_one_graph(args: tuple[Any, Any]) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]], str]:
    graph_id, graph = args
    num_freq = int(graph.omega_imag.shape[0])
    real_items: list[tuple[str, Any]] = []
    imag_items: list[tuple[str, Any]] = []

    for w_num in range(num_freq):
        real_items.append((f"{graph_id}_freq_{w_num}", _make_frequency_graph(graph, w_num, "real")))
        imag_items.append((f"{graph_id}_freq_{w_num}", _make_frequency_graph(graph, w_num, "imag")))

    has_vec = hasattr(graph, "ks_eigenvectors")
    return real_items, imag_items, f"graph={graph_id} num_freq={num_freq} ks_eigenvectors={has_vec}"


def _save_split_graphs(graphs: dict[Any, Any], output_dir: Path, workers: int) -> None:
    real_graphs: dict[str, Any] = {}
    imag_graphs: dict[str, Any] = {}

    print(
        "[split] splitting real/imag frequency graphs sequentially; "
        "the structure parsing stage already uses all requested CPU cores",
        flush=True,
    )
    for done, item in enumerate(graphs.items(), 1):
        real_items, imag_items, message = _split_one_graph(item)
        real_graphs.update(real_items)
        imag_graphs.update(imag_items)
        print(f"[split] {done}/{len(graphs)} {message}", flush=True)

    real_path = output_dir / "graph_data_se_w_real.npz"
    imag_path = output_dir / "graph_data_se_w_imag.npz"
    np.savez(real_path, graph=real_graphs)
    np.savez(imag_path, graph=imag_graphs)
    print(f"[save] {real_path} graphs={len(real_graphs)}", flush=True)
    print(f"[save] {imag_path} graphs={len(imag_graphs)}", flush=True)


def _verify_graphs(graphs: dict[Any, Any]) -> None:
    missing = [key for key, graph in graphs.items() if not hasattr(graph, "ks_eigenvectors")]
    if missing:
        raise RuntimeError(f"{len(missing)} generated graphs are missing ks_eigenvectors; first={missing[0]}")
    first_key = next(iter(graphs))
    first = graphs[first_key]
    print(
        "[verify] graph_data "
        f"num_graphs={len(graphs)} first_key={first_key} "
        f"ks_eigenvectors_shape={tuple(first.ks_eigenvectors.shape)} "
        f"dtype={first.ks_eigenvectors.dtype}",
        flush=True,
    )


def _verify_split_file(path: Path) -> None:
    data = np.load(path, allow_pickle=True)
    graphs = data["graph"].item()
    first_key = next(iter(graphs))
    first = graphs[first_key]
    print(
        "[verify] split "
        f"path={path.name} num_graphs={len(graphs)} first_key={first_key} "
        f"has_ks_eigenvectors={hasattr(first, 'ks_eigenvectors')} "
        f"shape={tuple(first.ks_eigenvectors.shape) if hasattr(first, 'ks_eigenvectors') else None}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="graph_data_gen_fhi_aims.yaml")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--split-workers", type=int, default=None)
    parser.add_argument("--backup-existing", action="store_true")
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    work_dir = Path.cwd().resolve()
    config_path = _resolve_path(args.config, work_dir)
    config = _load_config(config_path)
    output_dir = _resolve_path(config.get("graph_data_save_path", "./"), work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.backup_existing:
        backup_dir = _backup_existing(output_dir, args.tag)
        if backup_dir is not None:
            print(f"[backup] old graph files saved in {backup_dir}", flush=True)

    calc_pattern = str(_resolve_path(config.get("fhi_aims_out_path", ""), work_dir))
    calc_dirs = [path for path in glob.glob(calc_pattern) if os.path.isdir(path)]
    calc_dirs = natsort.natsorted(calc_dirs)
    if not calc_dirs:
        raise RuntimeError(f"no calculation directories found from pattern: {calc_pattern}")

    workers = max(1, min(args.workers, len(calc_dirs)))
    log_dir = output_dir / f"parallel_graph_logs_{args.tag}"
    print(f"[start] work_dir={work_dir}", flush=True)
    print(f"[start] config={config_path}", flush=True)
    print(f"[start] output_dir={output_dir}", flush=True)
    print(f"[start] calc_dirs={len(calc_dirs)} workers={workers}", flush=True)
    print(f"[start] worker_logs={log_dir}", flush=True)

    graphs: dict[Any, Any] = {}
    failures: list[tuple[int, str, str]] = []
    worker_args = [(idx, calc_dir, config, str(log_dir)) for idx, calc_dir in enumerate(calc_dirs)]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_one_structure, item) for item in worker_args]
        for done, future in enumerate(as_completed(futures), 1):
            idx, calc_dir, ok, graph, message = future.result()
            if ok:
                graphs[idx] = graph
                status = "ok"
            else:
                failures.append((idx, calc_dir, message))
                status = "failed"
            print(f"[graph] {done}/{len(futures)} idx={idx} {status} {message}", flush=True)

    if failures:
        print("[failed] generation failures:", flush=True)
        for idx, calc_dir, message in failures:
            print(f"  idx={idx} calc_dir={calc_dir} reason={message}", flush=True)
        raise RuntimeError(f"failed to process {len(failures)} structures")

    graphs = dict(sorted(graphs.items(), key=lambda item: item[0]))
    _verify_graphs(graphs)

    graph_path = output_dir / "graph_data.npz"
    np.savez(graph_path, graph=graphs)
    print(f"[save] {graph_path} graphs={len(graphs)}", flush=True)

    split_workers = args.split_workers if args.split_workers is not None else workers
    split_workers = max(1, min(split_workers, len(graphs)))
    _save_split_graphs(graphs, output_dir, split_workers)
    _verify_split_file(output_dir / "graph_data_se_w_real.npz")
    _verify_split_file(output_dir / "graph_data_se_w_imag.npz")
    print("[done] graph regeneration completed successfully", flush=True)


if __name__ == "__main__":
    main()
