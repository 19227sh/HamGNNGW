#!/bin/bash
#SBATCH -J h2o_keys_smoke
#SBATCH -p debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/data/home/df_iopcas_shenwd/HamGNN/tot_code/datasets/H2O_w/prepare.%j.log
set -euo pipefail

ROOT=/data/home/df_iopcas_shenwd/HamGNN/tot_code
DATA=$ROOT/datasets/H2O_w
ENV=/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_basis
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHOME=$ENV
export PYTHONPATH=$ROOT:$ENV/lib/python3.9/site-packages_basis:/data/home/df_iopcas_shenwd/miniconda3/envs/hamgnn_norm_loss/lib/python3.9/site-packages
export LD_LIBRARY_PATH=$ENV/lib
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"

python -S "$DATA/migrate_graph_keys.py" "$DATA/graph_data_se_w_real.npz" "$DATA/graph_data_se_w_real_keys_v4.npz"
python -S "$DATA/migrate_graph_keys.py" "$DATA/graph_data_se_w_imag.npz" "$DATA/graph_data_se_w_imag_keys_v4.npz"
python -S -m HamGNN_v_2_1.data.joint_data \
  --real "$DATA/graph_data_se_w_real_keys_v4.npz" \
  --imag "$DATA/graph_data_se_w_imag_keys_v4.npz" \
  --output "$DATA/graph_data_se_w_joint_keys_v4.npz"

python -S - <<'PY'
import numpy as np
from pathlib import Path

root = Path('/data/home/df_iopcas_shenwd/HamGNN/tot_code/datasets/H2O_w')
with np.load(root / 'graph_data_se_w_joint_keys_v4.npz', allow_pickle=True) as archive:
    graphs = archive['graph'].item()
assert graphs, 'joint graph archive is empty'
graph = next(iter(graphs.values()))
fields = graph if isinstance(graph, dict) else graph.to_dict()
required = ('Hon', 'Hoff', 'SEon_real', 'SEoff_real', 'SEon_imag', 'SEoff_imag', 'w')
missing = [field for field in required if field not in fields]
assert not missing, 'missing fields: %s' % missing
assert 'Hon0' not in fields and 'Hoff0' not in fields
assert fields['SEon_real'].shape == fields['SEon_imag'].shape
assert fields['SEoff_real'].shape == fields['SEoff_imag'].shape
assert fields['w'].numel() == 1
print('DATA_SMOKE_OK graphs=%d fields=%s no_H0_fields=True' % (len(graphs), ','.join(required)))

from HamGNN_v_2_1.config.config_parsing import load_config
config = load_config(str(root.parent.parent / 'config_examples/frequency_basis/config_self_energy_interface.yaml'))
assert config.setup.training_target == 'self_energy'
assert config.output_nets.HamGNN_out.freq_basis_enabled
assert config.output_nets.HamGNN_out.freq_basis_joint_real_imag
print('CONFIG_SMOKE_OK target=%s frequency_basis=%s' % (config.setup.training_target, config.output_nets.HamGNN_out.freq_basis_enabled))
PY
python -S -u "$ROOT/scripts/smoke_training_targets.py"
