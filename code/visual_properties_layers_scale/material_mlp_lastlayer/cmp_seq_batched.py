"""Check: sequential proj_head.fit_proj_head (_validation/seq_*) vs batched batched_head (mlp/...), compared fit by fit on the same unit."""
import json, sys, glob, os
import numpy as np, pandas as pd
a_dir, b_dir = sys.argv[1], sys.argv[2]
rows = []
for fa in sorted(glob.glob(f"{a_dir}/fits/*.npz")):
    n = os.path.basename(fa); fb = f"{b_dir}/fits/{n}"
    za, zb = np.load(fa), np.load(fb)
    da, db = json.loads(str(za["diag"])), json.loads(str(zb["diag"]))
    ca = {c["step"]: c["val_auroc"] for c in da["val_curve"]}; cb = {c["step"]: c["val_auroc"] for c in db["val_curve"]}
    st = sorted(set(ca) & set(cb))
    rows.append({"fit": n[:-4], "seq_best_step": da["best_step"], "bat_best_step": db["best_step"],
                 "seq_auc": round(da["best_val_auroc"], 4), "bat_auc": round(db["best_val_auroc"], 4),
                 "init_diff": abs(da["val_auroc_init"] - db["val_auroc_init"]),
                 "curve_maxdiff_first3": max(abs(ca[s] - cb[s]) for s in st[:3]),
                 "sval_corr": float(np.corrcoef(za["s_val"], zb["s_val"])[0, 1])})
d = pd.DataFrame(rows); print(d.to_string(index=False))
ma = pd.read_csv(f"{a_dir}/metrics.csv"); mb = pd.read_csv(f"{b_dir}/metrics.csv")
print(ma[["test_kind","combo","bacc"]].merge(mb[["test_kind","combo","bacc"]], on="test_kind", suffixes=("_seq","_bat")).to_string(index=False))
