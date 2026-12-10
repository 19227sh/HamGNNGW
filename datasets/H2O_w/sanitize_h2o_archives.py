"""Remove duplicate Hon0/Hoff0 fields from the canonical water graph archives."""
from pathlib import Path
import os
import shutil
import tempfile
import numpy as np

ROOT = Path('/data/home/df_iopcas_shenwd/HamGNN/tot_code/datasets/H2O_w')


def load_graphs(path):
    with np.load(path, allow_pickle=True) as archive:
        graphs = archive['graph'].item()
    if not isinstance(graphs, dict):
        raise TypeError('%s does not contain a graph dictionary' % path)
    return graphs


def clean_master():
    path = ROOT / 'graph_data.npz'
    graphs = load_graphs(path)
    removed = 0
    for graph in graphs.values():
        for field in ('Hon0', 'Hoff0'):
            if hasattr(graph, field):
                delattr(graph, field)
                removed += 1
    fd, temporary = tempfile.mkstemp(prefix='graph_data.clean.', suffix='.npz', dir=ROOT)
    os.close(fd)
    try:
        with open(temporary, 'wb') as stream:
            np.savez(stream, graph=graphs)
        checked = load_graphs(temporary)
        for graph in checked.values():
            if hasattr(graph, 'Hon0') or hasattr(graph, 'Hoff0'):
                raise AssertionError('duplicate H0 fields remain in graph_data.npz')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print('CLEAN_MASTER graphs=%d removed_fields=%d' % (len(graphs), removed), flush=True)


def replace_legacy_split(name):
    destination = ROOT / ('graph_data_se_w_%s.npz' % name)
    clean_source = ROOT / ('graph_data_se_w_%s_keys_v3.npz' % name)
    fd, temporary = tempfile.mkstemp(prefix=destination.stem + '.clean.', suffix='.npz', dir=ROOT)
    os.close(fd)
    try:
        shutil.copyfile(clean_source, temporary)
        with np.load(temporary, allow_pickle=True) as archive:
            graphs = archive['graph'].item()
        if any(hasattr(graph, 'Hon0') or hasattr(graph, 'Hoff0') for graph in graphs.values()):
            raise AssertionError('duplicate H0 fields remain in %s' % clean_source)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print('CLEAN_SPLIT channel=%s graphs=%d source=%s' % (name, len(graphs), clean_source.name), flush=True)


clean_master()
replace_legacy_split('real')
replace_legacy_split('imag')
