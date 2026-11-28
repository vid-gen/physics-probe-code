"""Save ABO mass MLP readout heads: retrain ONLY the selected (h, p, wd) of every fold (in-domain + 49 LOCO) with the
original seeds (0, 1, 2) and the original per-fold train-only StandardScaler, save weights + scaler, and compare the
per-seed and ensemble test predictions with the saved predictions_per_image.parquet.
usage: python mass_mlp_heads.py --model m [--key K] --item video_encoders_single_image
Output: T/results/<item>/heads/mass_mlp/<model>/<key>/{fold_<condition>.pt, check.json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

from sklearn.preprocessing import StandardScaler

import mass_probe.experiments.abo_mass_mlp_head as M
from mass_probe.data.abo_manifest import load_manifest
from mass_probe.probes.mlp_head import fit_mlp_head
from mass_probe.v2_fair.readout.stores import MassStore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--item", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-folds", type=int, default=0, help="test only")
    ap.add_argument("--out-base", default=None, help="test only")
    a = ap.parse_args()
    runs = sorted((T / "results/single_image_mass_mlp").glob(f"{a.model}__*"))
    rdir = [r for r in runs if a.key is None or r.name == f"{a.model}__{a.key}"][0]
    key = rdir.name.split("__", 1)[1]
    out = T / "results" / a.item / "heads/mass_mlp" / a.model / key
    out.mkdir(parents=True, exist_ok=True)
    cfg = M.AboMlpHeadConfig(model=a.model, store_path=str(T / "features/mass136" / a.model), layer=key, device=a.device)
    manifest = load_manifest(C / cfg.manifest_path)
    valid = manifest[manifest["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
    ms = MassStore.open(a.model, T / "features/mass136" / a.model)
    x_all = ms.load(key, valid["row_id"].to_numpy(np.int64)).astype(np.float32)
    y_all = valid[cfg.label_column].to_numpy(np.float64)
    folds, _ = M._build_folds(valid, cfg)
    if a.max_folds:
        folds = folds[: a.max_folds]
    if a.out_base:
        out = Path(a.out_base) / a.model / key
        out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(rdir / "selected_per_fold.csv")
    sel = sel[sel["head"] == "mlp"].set_index("condition")
    pred = pd.read_parquet(rdir / "predictions_per_image.parquet")
    t0 = time.time()
    worst = {"seed": 0.0, "ensemble": 0.0}
    per = []
    for fold in folds:
        done = out / f"fold_{fold.condition}.pt"
        r = sel.loc[fold.condition]
        h, p, wd = int(r["h"]), float(r["p"]), float(r["wd"])
        scaler = StandardScaler().fit(x_all[fold.train_pos])
        x_tr = scaler.transform(x_all[fold.train_pos]).astype(np.float32)
        x_va = scaler.transform(x_all[fold.val_pos]).astype(np.float32)
        x_te = scaler.transform(x_all[fold.test_pos]).astype(np.float32)
        hc = M._head_cfg(cfg, h, p, wd, loss="l1")
        sds, preds = [], []
        for seed in cfg.seeds:
            f = fit_mlp_head(x_tr, y_all[fold.train_pos], x_va, y_all[fold.val_pos], cfg=hc, seed=int(seed))
            sds.append({k: v.detach().cpu() for k, v in f.estimator.module.state_dict().items()})
            preds.append(f.predict(x_te).astype(np.float64))
        rows = valid["row_id"].to_numpy(np.int64)[fold.test_pos]
        q = pred[pred.condition == fold.condition]
        diffs = {}
        for name, pv in [(f"seed{s}", preds[i]) for i, s in enumerate(cfg.seeds)] + [("ensemble", np.mean(preds, 0))]:
            ref = q[q.seed_mode == name].set_index("row_id").loc[rows, "pred_log2"].to_numpy(np.float64)
            diffs[name] = float(np.max(np.abs(ref - pv)))
        worst["seed"] = max(worst["seed"], *(v for k, v in diffs.items() if k != "ensemble"))
        worst["ensemble"] = max(worst["ensemble"], diffs["ensemble"])
        torch.save({"model": a.model, "key": key, "protocol": fold.protocol, "condition": fold.condition,
                    "config": {"h": h, "p": p, "wd": wd, "activation": "gelu", "loss": "l1",
                               "arch": "mass_probe.probes.mlp_head._build_module (2 hidden layers)"},
                    "seeds": list(cfg.seeds), "state_dicts": sds,
                    "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                    "rule": "pred_log2 = mean over seeds of module(((x - scaler_mean) / scaler_scale).float32)",
                    "max_abs_diff_vs_saved_predictions": diffs}, done)
        per.append({"condition": fold.condition, "h": h, "p": p, "wd": wd, **diffs})
    chk = {"model": a.model, "key": key, "n_folds": len(folds), "max_abs_diff_seed": worst["seed"],
           "max_abs_diff_ensemble": worst["ensemble"], "seconds": round(time.time() - t0, 1), "per_fold": per,
           "source_predictions": str(rdir / "predictions_per_image.parquet")}
    (out / "check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps({k: v for k, v in chk.items() if k != "per_fold"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
