"""Pair real/imaginary NPZ targets by key, retaining the real file's sample order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _fields(graph):
    return dict(graph) if isinstance(graph, dict) else graph.to_dict()


def _equal(left, right):
    if isinstance(left, (torch.Tensor, np.ndarray)) or isinstance(right, (torch.Tensor, np.ndarray)):
        left, right = torch.as_tensor(left), torch.as_tensor(right)
        return left.shape == right.shape and torch.equal(left, right)
    return left == right


def pair_graphs(real, imag):
    if set(real) != set(imag):
        raise ValueError("Real/imag graph keys differ: %s / %s" % (len(real), len(imag)))
    paired = {}
    required = ('z', 'pos', 'edge_index', 'inv_edge_idx', 'w', 'Hon', 'Hoff', 'SEon', 'SEoff')
    for key, real_graph in real.items():
        left, right = _fields(real_graph), _fields(imag[key])
        for field in required:
            if field not in left or field not in right:
                raise ValueError("%s is missing required field %s" % (key, field))
        if set(left) != set(right):
            raise ValueError("%s real/imag field names differ." % key)
        for field in left:
            if field == 'data_type' and left[field] == 'real' and right[field] == 'imag':
                continue
            if field.startswith(('SEon', 'SEoff', 'self_energy', 'iSEon', 'iSEoff')):
                continue
            if not _equal(left[field], right[field]):
                raise ValueError("%s real/imag mismatch in %s" % (key, field))
        for field in ('SEon', 'SEoff'):
            if left[field].shape != right[field].shape:
                raise ValueError("%s target shape mismatch: %s" % (key, field))
            for channel, graph in [('real', left), ('imag', right)]:
                target = torch.as_tensor(graph[field])
                if target.is_complex() or not torch.isfinite(target).all():
                    raise ValueError("%s %s %s must be real-valued and finite." % (key, channel, field))
        w = torch.as_tensor(left['w']).reshape(-1)
        if w.numel() != 1 or not torch.isfinite(w).all():
            raise ValueError("%s requires one finite w value." % key)
        result = dict(left)
        # Hon/Hoff remain the static Hamiltonian, shared by the two channels.
        result.update(SEon_real=left['SEon'], SEoff_real=left['SEoff'],
                      SEon_imag=right['SEon'], SEoff_imag=right['SEoff'])
        result['data_type'] = 'joint_real_imag'
        result.pop('SEon', None)
        result.pop('SEoff', None)
        result.pop('Hon0', None)
        result.pop('Hoff0', None)
        result.pop('self_energy', None)
        result.pop('self_energy_real', None)
        result.pop('self_energy_imag', None)
        paired[key] = result
    return paired


def load_graphs(path):
    with np.load(path, allow_pickle=True) as archive:
        graphs = archive['graph'].item()
    if not isinstance(graphs, dict):
        raise ValueError("Joint conversion requires an NPZ graph dictionary with explicit sample keys.")
    return graphs


def merge_npz(real_path, imag_path, output_path):
    path = Path(output_path)
    if path.suffix != '.npz':
        raise ValueError('output must end with .npz')
    if path.exists() or path.resolve() in (Path(real_path).resolve(), Path(imag_path).resolve()):
        raise ValueError('output must be a new file distinct from both inputs')
    print('Loading and validating both channels...', flush=True)
    paired = pair_graphs(load_graphs(real_path), load_graphs(imag_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of a dataset.
    with path.open('xb') as stream:
        np.savez(stream, graph=paired)
    report = dict(real=str(Path(real_path).resolve()), imag=str(Path(imag_path).resolve()),
                  graphs=len(paired), sample_order='real_file',
                  sample_keys=list(paired), pairing='by_key_with_geometry_and_frequency_checks')
    path.with_suffix('.pairing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Saved %s paired graphs to %s' % (len(paired), path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', required=True)
    parser.add_argument('--imag', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    merge_npz(args.real,args.imag,args.output)


if __name__ == '__main__':
    main()
