"""Heads completeness + replay check before deleting features.

usage: python heads_check.py <mass|paco> <model>   -> results/<task>/<model>/heads_check.json and HEADS_OK (only if all pass)
mass : every key has a ridge head (in-domain + 49 LOCO folds) and an in-domain MLP head; the val-selected MLP key has
       all-fold MLP heads (mlp_full); replays (on the features, before they are deleted): ridge @ ridge-selected key
       (in-domain + one LOCO fold) and MLP in-domain @ MLP-best key reproduce the saved predictions.
paco : every key x 6 splits has an MLP (R4) unit with DONE + 3 seed weights; frozen R0/R1/R3 head at the selected key.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise"
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
import numpy as np
import pandas as pd

SPLITS = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")


def keys_of(m, task):
    for line in (Path(os.environ.get("VPLS_CODE", "")) / "layerwise/image_properties/keys.txt").read_text().splitlines():
        a = line.split()
        if a[0] == m:
            return a[1].split(",") if task == "mass" else a[2].split(",")
    raise KeyError(m)


def mass(m, rep):
    import torch
    from mass_probe.v2_fair.readout import save_heads as SH
    from mass_probe.v2_fair.readout.stores import MassStore
    R = T2 / f"results/abo_mass/{m}"
    keys = keys_of(m, "mass")
    miss = []
    for k in keys:
        h = R / f"heads/ridge/{m}/{k}/head.npz"
        if not h.is_file():
            miss.append(f"ridge {k}")
        elif len(np.load(h)["fold_names"]) != 50:
            miss.append(f"ridge folds {k}")
        if not (R / f"mlp/{k}/DONE").is_file() or not (R / f"heads/mass_mlp/{k}/fold_random_split.pt").is_file():
            miss.append(f"mlp {k}")
    best = json.loads((R / "mlp_best_layer.json").read_text())["best_key"]
    nfull = len(list((R / f"heads/mass_mlp_full/{best}").glob("fold_*.pt")))
    if nfull != 50 or not (R / f"mlp_full/{best}/DONE").is_file():
        miss.append(f"mlp_full {best} ({nfull} heads)")
    rep["missing"] = miss
    ms = MassStore.open(m, T2 / f"features/mass136/{m}")
    sel = json.loads((R / f"ridge/mass136/{m}/selected.json").read_text())["selected_key"]
    pp = pd.read_parquet(R / f"ridge/mass136/{m}/keys/{sel}/predictions_per_image.parquet")
    diffs = {}
    for prot, cond in (("in_domain_test", None), ("loco", None)):
        sub = pp[pp["protocol"] == prot]
        if cond is None:
            cond = sub["condition"].iloc[0]
        sub = sub[sub["condition"] == cond]
        X = ms.load(sel, sub["row_id"].to_numpy(np.int64))
        fold = "in_domain_test" if prot == "in_domain_test" else cond
        p = SH.replay_ridge(R / f"heads/ridge/{m}/{sel}", X, fold)
        diffs[f"ridge {sel} {cond}"] = float(np.abs(p - sub["pred_log2"].to_numpy()).max())
    hd = torch.load(R / f"heads/mass_mlp/{best}/fold_random_split.pt", weights_only=False)
    pm = pd.read_parquet(R / f"mlp/{best}/predictions.parquet")
    X = ms.load(best, pm["row_id"].to_numpy(np.int64)).astype(np.float32)
    Xs = ((X - hd["scaler_mean"]) / hd["scale"]).astype(np.float32)
    from torch import nn
    preds = []
    for sd in hd["state_dicts"]:
        h = sd["0.weight"].shape[0]
        net = nn.Sequential(nn.Linear(X.shape[1], h), nn.GELU(), nn.Dropout(0), nn.Linear(h, h), nn.GELU(), nn.Dropout(0),
                            nn.Linear(h, 1))
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            preds.append(net(torch.from_numpy(Xs)).reshape(-1).double().numpy())
    diffs[f"mlp {best} in-domain"] = float(np.abs(np.mean(preds, 0) - pm["pred_log2"].to_numpy()).max())
    rep["replay_max_abs_diff"] = diffs
    rep["ok"] = (not miss) and all(v < 1e-3 for v in diffs.values())
    rep["ridge_selected"], rep["mlp_best"] = sel, best


def paco(m, rep):
    R = T2 / f"results/paco_material/{m}"
    keys = keys_of(m, "paco")
    miss = []
    for k in keys:
        for s in SPLITS:
            d = R / f"mlp/{k}/{s}"
            if not (d / "DONE").is_file() or len(list((d / "weights").glob("*.pt"))) != 3:
                miss.append(f"mlp {k} {s}")
    sel = json.loads((R / f"frozen/material/paco/{m}/selected.json").read_text())["selected_key"]
    if not list((R / "heads/frozen_R0R1R3").glob(f"*/{sel}/**/head.npz")) and not list((R / "heads/frozen_R0R1R3").glob(f"*/{sel}/head.npz")):
        miss.append(f"frozen head {sel}")
    rep["missing"] = miss
    rep["frozen_selected"] = sel
    rep["ok"] = not miss


def main():
    task, m = sys.argv[1], sys.argv[2]
    rep = {"task": task, "model": m}
    (mass if task == "mass" else paco)(m, rep)
    d = T2 / ("results/abo_mass" if task == "mass" else "results/paco_material") / m
    (d / "heads_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "missing"}), "missing:", rep["missing"][:10])
    if rep["ok"]:
        (d / "HEADS_OK").write_text("ok")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
