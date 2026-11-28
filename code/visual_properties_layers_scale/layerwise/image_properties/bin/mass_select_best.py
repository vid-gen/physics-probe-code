"""Pick the MLP layer for ABO mass on validation only (in-domain val MAE of the selected combo, seed-averaged best-val),
over every key of the all-layer store; ties -> earlier (shallower) key.  Writes results/abo_mass/<m>/mlp_best_layer.json
and prints the key.  usage: python mass_select_best.py <model>"""
import os
import json, sys, re
from pathlib import Path
T2 = Path(os.path.join(os.environ.get("OUTPUT_ROOT", ""), "paper_runs_20261106_layerwise"))
m = sys.argv[1]
d = T2 / f"results/abo_mass/{m}/mlp"
rows = []
for k in d.iterdir():
    f = k / "metrics.json"
    if f.is_file():
        j = json.loads(f.read_text())
        rows.append((j["val_mae_log2_in_domain"], k.name, j["in_domain_test"]["mae_log2"]))
def order(k):
    mm = re.match(r"L(\d+)", k)
    return -1 if k == "enc" else int(mm.group(1))
rows.sort(key=lambda r: (r[0], order(r[1])))
best = rows[0]
out = {"model": m, "criterion": "min in-domain val MAE_log2 (selected combo, 3-seed mean of best-val epochs); test not used",
       "best_key": best[1], "val_mae_log2": best[0], "in_domain_test_mae_log2": best[2], "n_keys": len(rows),
       "ranking": [{"key": r[1], "val": r[0], "test": r[2]} for r in rows]}
(T2 / f"results/abo_mass/{m}/mlp_best_layer.json").write_text(json.dumps(out, indent=1))
print(best[1])
