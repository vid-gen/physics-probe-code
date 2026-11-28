"""Align engine/gpu_metrics.bootstrap_metrics_gpu with the original CPU
touch_probe.metrics.bootstrap_metrics on saved test sims (OOF over 5 folds).
Usage: python check_gpu_bootstrap.py <sims_test_*.parquet> [...] --subsets all,pos_cross_sensor
Writes a json next to --out."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(WORK / "engine"))
import numpy as np
import pandas as pd

from touch_probe import metrics as M
import gpu_metrics as GM
from evaluate import S22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--subsets", default="all")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = []
    for f in a.files:
        df = pd.read_parquet(f)
        uni = M.PairUniverse(df.a_id.to_numpy(), df.b_id.to_numpy(), df.label.to_numpy())
        sim = df.sim.to_numpy().astype(np.float64)
        for sub in a.subsets.split(","):
            mask = S22.subset_mask(df, sub)
            t0 = time.time()
            pc, rc = M.bootstrap_metrics(uni, sim, mask)
            t_cpu = time.time() - t0
            t0 = time.time()
            pg, rg = GM.bootstrap_metrics_gpu(uni, sim, mask)
            t_gpu = time.time() - t0
            lo_c, hi_c = M.percentile_ci(rc)
            lo_g, hi_g = M.percentile_ci(rg)
            ent = {"file": str(f), "subset": sub, "n_pairs": int(mask.sum()),
                   "cpu_s": round(t_cpu, 1), "gpu_s": round(t_gpu, 1),
                   "point_auroc_cpu": pc["auroc"], "point_auroc_gpu": pg["auroc"],
                   "max_abs_point_diff": float(max(abs(pc[m] - pg[m]) for m in M.METRIC_NAMES
                                                   if np.isfinite(pc[m]))),
                   "max_abs_rep_diff_per_metric": {
                       m: float(np.nanmax(np.abs(rc[:, i] - rg[:, i])))
                       for i, m in enumerate(M.METRIC_NAMES)},
                   "max_abs_ci_endpoint_diff_per_metric": {
                       m: float(max(abs(lo_c[i] - lo_g[i]), abs(hi_c[i] - hi_g[i])))
                       for i, m in enumerate(M.METRIC_NAMES)},
                   "nan_pattern_equal": bool(np.array_equal(np.isnan(rc), np.isnan(rg)))}
            ent["max_abs_ci_endpoint_diff"] = max(ent["max_abs_ci_endpoint_diff_per_metric"].values())
            ent["max_abs_rep_diff"] = max(ent["max_abs_rep_diff_per_metric"].values())
            print(json.dumps({k: ent[k] for k in ("file", "subset", "cpu_s", "gpu_s",
                                                  "max_abs_point_diff", "max_abs_rep_diff",
                                                  "max_abs_ci_endpoint_diff")}), flush=True)
            res.append(ent)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
