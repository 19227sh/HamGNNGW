"""Short CPU checks on actual water graphs; no production training."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from HamGNN_v_2_1.config.config_parsing import load_config
from HamGNN_v_2_1.main import build_hamgnn_model
from HamGNN_v_2_1.models.Model import Model
from HamGNN_v_2_1.data.joint_data import load_graphs
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--graph-data', type=Path, help='optional graph NPZ; defaults to the bundled two-graph smoke fixture')
args = parser.parse_args()
fixture_path = root / 'validation/fixtures/water_joint_smoke.npz'
full_data_path = root / 'datasets/H2O_w/graph_data_se_w_joint_keys_v3.npz'
graph_path = args.graph_data or (fixture_path if fixture_path.is_file() else full_data_path)
if not graph_path.is_absolute():
    graph_path = root / graph_path
from datetime import datetime, timezone
report = {'run_utc': datetime.now(timezone.utc).isoformat(), 'status': 'RUNNING', 'source_root': str(root), 'graph_data': str(graph_path), 'python': sys.executable, 'device': 'cpu', 'threads': 1}
torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)
torch.manual_seed(42)
joint = load_graphs(graph_path)
for key, graph in joint.items():
    fields = graph if isinstance(graph, dict) else graph.to_dict()
    assert 'Hon0' not in fields and 'Hoff0' not in fields, key
keys = list(joint)[:2]
joint_graphs = [Data(**(joint[k] if isinstance(joint[k], dict) else joint[k].to_dict())) for k in keys]
real_graphs = joint_graphs

for mode in ('hamiltonian', 'self_energy_joint'):
    started = time.monotonic()
    config = load_config(str(root / 'datasets/H2O_w/config_hamiltonian.yaml'))
    config.setup.training_target = 'hamiltonian' if mode == 'hamiltonian' else 'self_energy'
    out = config.output_nets.HamGNN_out
    out.add_H0 = False
    out.zero_point_shift = False
    out.freq_basis_enabled = mode in ('self_energy_basis', 'self_energy_joint')
    out.freq_basis_joint_real_imag = mode == 'self_energy_joint'
    out.freq_basis_num = 4
    out.freq_basis_eps_min = .001
    out.freq_basis_eps_max = 400.
    out.freq_basis_range_mode = 'manual'
    out.freq_basis_type = 'spectral_real_kernel'
    out.freq_basis_include_static = False
    out.normalize_hamiltonian = False
    out.symmetrize = True
    out.freq_basis_output_derivative = False
    rep = config.representation_nets.HamGNN_pre
    rep.irreps_node_features = '4x0e+2x1o+2x2e'
    rep.irreps_edge_sh = '0e+1o+2e'
    rep.num_layers = 1
    rep.num_radial = 4
    rep.radial_MLP = [4]
    representation, output, _ = build_hamgnn_model(config)
    channels = (('self_energy_real','self_energy_imag') if mode == 'self_energy_joint' else ('self_energy',) if mode.startswith('self_energy') else ('hamiltonian',))
    losses = [dict(metric=torch.nn.L1Loss(), prediction=c, target=c, loss_weight=1.) for c in channels]
    model = Model(representation, output, losses, [])
    model.log = lambda *a, **k: None
    graphs = joint_graphs if mode == 'self_energy_joint' else real_graphs
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    values = []
    for step in range(2):
        optimizer.zero_grad()
        batch = Batch.from_data_list([g.clone() for g in graphs])
        saved_h = batch.Hon.clone()
        if mode == 'hamiltonian':
            del batch.w
        prediction = model(batch)
        torch.testing.assert_close(batch.Hon, saved_h, rtol=0, atol=0)
        for c in channels:
            assert prediction[c].shape == batch[c].shape
        if mode.startswith('self_energy') and mode != 'self_energy_joint':
            expected = output.concatenate_hamiltonians_by_crystal(batch,batch.SEon,batch.SEoff)
            torch.testing.assert_close(batch.self_energy,expected,rtol=0,atol=0)
        elif mode == 'hamiltonian':
            expected = output.concatenate_hamiltonians_by_crystal(batch,batch.Hon,batch.Hoff)
            torch.testing.assert_close(batch.hamiltonian,expected,rtol=0,atol=0)
        loss = model.calculate_loss(batch,prediction,'training')
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.representation.parameters() if p.grad is not None]
        assert grads and sum(float(g.abs().sum()) for g in grads)>0
        optimizer.step()
        values.append(float(loss.detach()))
    batch = Batch.from_data_list([g.clone() for g in graphs])
    model.eval()
    with torch.no_grad():
        original = model(batch.clone())
        changed = batch.clone(); changed.w = changed.w * 2 + 1
        other = model(changed)
    delta = max(float((original[c]-other[c]).abs().max()) for c in channels)
    assert delta == 0 if mode == 'hamiltonian' else delta > 0
    report[mode] = dict(graphs=len(graphs), optimizer_steps=2, losses=values, frequency_change_max=delta,seconds=time.monotonic()-started,parameters=sum(p.numel() for p in model.parameters()))
    print('PASS',mode,report[mode],flush=True)
    if mode == 'self_energy_joint':
        model.log = Model.log.__get__(model,Model)
        loader = DataLoader([g.clone() for g in graphs],batch_size=2)
        log_dir = root / 'validation/trainer'
        trainer = pl.Trainer(gpus=0,max_epochs=1,limit_train_batches=1,limit_val_batches=1,limit_test_batches=1,num_sanity_val_steps=0,progress_bar_refresh_rate=0,logger=TensorBoardLogger(str(log_dir),name='smoke'),log_every_n_steps=1)
        trainer.fit(model,train_dataloader=loader,val_dataloaders=loader)
        trainer.test(model,test_dataloaders=loader)
        report['trainer'] = 'one train, validation and test batch; checkpoint and predictions saved'

report_path = root / 'validation/smoke_report.json'
report_path.parent.mkdir(exist_ok=True)
report['status'] = 'PASS'
report_path.write_text(json.dumps(report,indent=2))
print('ALL_SMOKE_TESTS_PASSED',report_path,flush=True)
