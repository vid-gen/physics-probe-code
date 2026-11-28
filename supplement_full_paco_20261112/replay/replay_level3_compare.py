"""Level-3 replay, step 2 (CPU): re-score the released test pairs whose two instances lie in the re-extracted images,
using the released linear read-out heads, and compare with the released per-pair scores / decisions.

Usage: python replay/replay_level3_compare.py --store <OUTPUT_ROOT>/features/videomaev2_g/fbmax4/paco_material/videomaev2_g
Writes/updates the level-3 rows of replay/replay_errors.csv.
"""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "shared" / "src"))
from mass_probe.v2_fair.readout.stores import MaterialStore
from mass_probe.v2_fair.readout.save_heads import replay_material

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True); ap.add_argument("--model", default="videomaev2_g")
ap.add_argument("--release-model", default="videomaev2_vitg"); ap.add_argument("--key", default="L30")
ap.add_argument("--set", default="paco_unified")
a = ap.parse_args()
canon = pd.read_parquet(Path(os.environ.get("CANON_ROOT", ROOT / "manifests/canon")) / "features/material_pair/paco/vitl16/index.parquet")
st = MaterialStore.open(a.model, "paco", Path(a.store), canon, allow_partial=True)
F = st.load(a.key)
ok = st.covered & np.isfinite(F).all(1)
row = {(int(i), int(x)): r for r, (i, x) in enumerate(zip(canon.image_id, canon.ann_id))}
pred = pd.read_parquet(ROOT / "predictions" / a.release_model / a.set / "predictions.parquet")
ia = np.array([row[(int(i), int(x))] for i, x in zip(pred.image_id_a, pred.ann_id_a)])
ib = np.array([row[(int(i), int(x))] for i, x in zip(pred.image_id_b, pred.ann_id_b)])
sel = ok[ia] & ok[ib]
pred, ia, ib = pred[sel].reset_index(drop=True), ia[sel], ib[sel]
F = np.where(np.isfinite(F), F, 0.0)
head_dir = ROOT / "readouts" / a.release_model / a.set / "heads" / a.key
z = np.load(head_dir / "head.npz")
out = []
for (split, ro), g in pred.groupby(["split_name", "readout"]):
    s = replay_material(head_dir, F, split, ro, ia[g.index], ib[g.index])
    thr = float(z[f"{split}__{ro}__threshold"])
    err = float(np.max(np.abs(s - g.score.to_numpy()))) if len(g) else float("nan")
    flips = int(np.sum((s >= thr).astype(int) != g.pred.to_numpy()))
    out.append({"item": f"{a.release_model}/{a.set}/{a.key}/{split}/{ro}", "level": 3, "n_samples": len(g),
                "max_abs_err": f"{err:.3g}", "metric_paper": "", "metric_replay": f"decision flips {flips}/{len(g)}",
                "status": "ok" if flips == 0 and err <= 1e-3 else "check",
                "note": f"re-extracted {int(st.covered.sum())} instances from the replay images; score = released head on new features vs released score"})
p = ROOT / "replay" / "replay_errors.csv"
rows = [r for r in csv.DictReader(open(p)) if r["level"] != "3"] if p.exists() else []
with open(p, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["item", "level", "n_samples", "max_abs_err", "metric_paper", "metric_replay", "status", "note"])
    w.writeheader(); w.writerows(rows + out)
for r in out: print(r)
