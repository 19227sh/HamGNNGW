"""Create the tiny, redistributable water graph fixture used by the CPU smoke test."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from HamGNN_v_2_1.data.joint_data import load_graphs

root = Path(__file__).resolve().parents[1]
source = root / "datasets/H2O_w/graph_data_se_w_joint_keys_v3.npz"
target = root / "validation/fixtures/water_joint_smoke.npz"
if target.exists():
    raise SystemExit(f"Refusing to overwrite existing fixture: {target}")
graphs = load_graphs(source)
items = list(graphs.items())[:2]
if len(items) != 2:
    raise SystemExit(f"Expected at least two graphs, found {len(items)}")
for key, graph in items:
    fields = graph if isinstance(graph, dict) else graph.to_dict()
    if "Hon0" in fields or "Hoff0" in fields:
        raise SystemExit(f"Obsolete keys found in graph {key}")
target.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(target, graph=dict(items))
print(f"Created {target} with {len(items)} graphs ({target.stat().st_size} bytes)")
