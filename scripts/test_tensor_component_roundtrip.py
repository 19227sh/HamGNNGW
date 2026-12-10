import argparse
import math

import numpy as np
import torch
from e3nn import o3

from HamGNN_v_2_1.models.hamgnn_output import HamGNNPlusPlusOut


def load_first_graph(path):
    with np.load(path, allow_pickle=True) as npz_data:
        graph_container = npz_data["graph"].item()

    if isinstance(graph_container, dict):
        return graph_container[sorted(graph_container.keys())[0]]
    return graph_container[0]


def build_output_module(nao_max, ham_type):
    return HamGNNPlusPlusOut(
        irreps_in_node=o3.Irreps("1x0e"),
        irreps_in_edge=o3.Irreps("1x0e"),
        nao_max=nao_max,
        ham_type=ham_type,
        ham_only=True,
        soc_switch=False,
        add_H0=False,
        calculate_sparsity=False,
    )


def max_abs_diff(a, b):
    return (a - b).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-data", required=True)
    parser.add_argument("--ham-type", default="openmx")
    parser.add_argument("--atol", type=float, default=5e-5)
    args = parser.parse_args()

    graph = load_first_graph(args.graph_data)
    nao_max = int(math.isqrt(graph.Hon.shape[-1]))
    if nao_max * nao_max != graph.Hon.shape[-1]:
        raise ValueError(f"Cannot infer square nao_max from Hon shape {tuple(graph.Hon.shape)}")

    model = build_output_module(nao_max=nao_max, ham_type=args.ham_type)
    dims = model.hamiltonian_irreps_dimensions.tolist()

    torch.manual_seed(20260526)
    spherical = torch.randn(7, model.hamiltonian_irreps.dim)
    merged = model.merge_tensor_components(torch.split(spherical, dims, dim=-1))
    expanded = model.expand_tensor_components(merged)
    random_internal_diff = max_abs_diff(spherical, expanded)

    reordered = model.reorder_matrix(merged)
    expanded_from_reordered = model.expand_tensor_components(reordered, matrix_is_reordered=True)
    random_reordered_diff = max_abs_diff(spherical, expanded_from_reordered)

    hon_components = model.expand_tensor_components(graph.Hon, matrix_is_reordered=True)
    hon_roundtrip = model.reorder_matrix(model.merge_tensor_components(torch.split(hon_components, dims, dim=-1)))
    hon_diff = max_abs_diff(graph.Hon, hon_roundtrip)

    hoff_components = model.expand_tensor_components(graph.Hoff, matrix_is_reordered=True)
    hoff_roundtrip = model.reorder_matrix(model.merge_tensor_components(torch.split(hoff_components, dims, dim=-1)))
    hoff_diff = max_abs_diff(graph.Hoff, hoff_roundtrip)

    print(f"nao_max={nao_max}")
    print(f"irreps_dim={model.hamiltonian_irreps.dim}")
    print(f"random_internal_expand_merge_max_abs={random_internal_diff:.8e}")
    print(f"random_reordered_expand_merge_max_abs={random_reordered_diff:.8e}")
    print(f"dataset_Hon_roundtrip_max_abs={hon_diff:.8e}")
    print(f"dataset_Hoff_roundtrip_max_abs={hoff_diff:.8e}")

    failures = {
        "random_internal": random_internal_diff,
        "random_reordered": random_reordered_diff,
        "dataset_Hon": hon_diff,
        "dataset_Hoff": hoff_diff,
    }
    bad = {name: value for name, value in failures.items() if value > args.atol}
    if bad:
        raise SystemExit(f"Round-trip test failed with tolerance {args.atol}: {bad}")

    print("roundtrip_ok=True")


if __name__ == "__main__":
    main()
