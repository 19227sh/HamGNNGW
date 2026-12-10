"""Convert legacy frequency-split graphs to separate Hamiltonian/self-energy keys."""
import argparse
from pathlib import Path

import numpy as np
import torch


def convert(input_path, output_path):
    source = Path(input_path)
    destination = Path(output_path)
    if destination.exists() or destination.resolve() == source.resolve():
        raise FileExistsError("Output must be a new file distinct from the input.")
    with np.load(source, allow_pickle=True) as archive:
        graphs = archive["graph"].item()
    converted = {}
    for key, original in graphs.items():
        graph = original.clone() if hasattr(original, "clone") else original
        if not all(hasattr(graph, name) for name in ("Hon", "Hoff")):
            raise ValueError("%s lacks Hon/Hoff fields." % key)
        if hasattr(graph, "Hon0") and hasattr(graph, "Hoff0"):
            # Legacy frequency graphs stored self-energy in Hon/Hoff and H in Hon0/Hoff0.
            graph.SEon = graph.Hon.clone()
            graph.SEoff = graph.Hoff.clone()
            graph.Hon = graph.Hon0.clone()
            graph.Hoff = graph.Hoff0.clone()
        elif not all(hasattr(graph, name) for name in ("SEon", "SEoff")):
            raise ValueError("%s has neither legacy H0 fields nor separated SEon/SEoff." % key)
        for name in ("Hon0", "Hoff0"):
            if hasattr(graph, name):
                delattr(graph, name)
        graph.self_energy = torch.cat([graph.SEon, graph.SEoff], dim=0)
        graph.hamiltonian = torch.cat([graph.Hon, graph.Hoff], dim=0)
        converted[key] = graph
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez(stream, graph=converted)
    print("Converted %d graphs: %s -> %s" % (len(converted), source, destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    convert(args.input, args.output)
