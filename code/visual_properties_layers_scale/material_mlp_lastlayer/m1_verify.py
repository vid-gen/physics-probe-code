#!/usr/bin/env python
"""Feature check: rerun R3 (LDA) and R0 (cosine) on the newly extracted last-layer features and compare with $PROBE_REPO/results/v2_fair/material/<ds>/<model>/.

Pass criterion: |new - old| <= 0.002 for the three table numbers (unseen materials S2uu mean / seen materials S1 / same-category pairs S3) x {R3, R0}
(R0 is comparable only when the previously selected layer = last layer; MAE ABO previously selected L18, so only R3 is compared). The per-row (per fold, per test_kind) max difference is only reported.
mae_vitl16 ABO additionally computes R0 and R1 at L24 (the main table uses the last layer).
Writes $M/m1/<model>.json (pass flag + details) and $M/m1/<model>_<ds>_metrics.csv; writes <model>.PASS on pass, <model>.FAIL otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib
from mlib import MT, S2_UU_FOLDS, V2

TOL = 0.002
KEYS = ["split_name", "test_kind", "group"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    m = args.model
    out = mlib.M / "m1"
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{m}.PASS").is_file():
        print(f"[M1] {m} already passed, skipping")
        return 0
    rep = {"model": m, "tol": TOL, "datasets": {}, "started": time.strftime("%F %T")}
    ok_all = True
    for ds in mlib.DATASETS:
        ctx, F, key, info = mlib.model_context(ds, m)
        old_dir = V2 / "material" / ds / m
        sel = json.loads((old_dir / "selected.json").read_text())["selected_key"]
        readouts = ["R3", "R0"] + (["R1"] if (m == "mae_vitl16" and ds == "abo") else [])
        res = MT.evaluate_key(F, ctx, m, key, readouts=tuple(readouts), device="cuda")
        new = pd.DataFrame(res["metrics"])
        new.drop(columns=[c for c in ("extra",) if c in new.columns]).to_csv(out / f"{m}_{ds}_metrics.csv", index=False)
        pd.DataFrame(res["hp"]).assign(extra=lambda d: d["extra"].map(json.dumps)).to_csv(
            out / f"{m}_{ds}_hyperparams.csv", index=False)
        old_r3 = pd.read_csv(old_dir / "metrics_R3_allkeys.csv")
        old_r3 = old_r3[(old_r3["key"] == key) & (old_r3["readout"] == "R3")]
        olds = [old_r3]
        if sel == key:
            om = pd.read_csv(old_dir / "metrics.csv")
            olds.append(om[om["readout"] == "R0"])
        old = pd.concat(olds, ignore_index=True)
        d = {"key": key, "old_selected": sel, **info, "seconds": res["seconds"], "cells": {}}
        sm_new = MT.summarize_key(new, ds, S2_UU_FOLDS[ds])
        sm_old = MT.summarize_key(old, ds, S2_UU_FOLDS[ds])
        for ro in sorted(old["readout"].unique()):
            for cell in (f"S2uu_{ro}_mean", f"S1_{ro}_bacc", f"S3_{ro}_bacc"):
                a, b = sm_new.get(cell, np.nan), sm_old.get(cell, np.nan)
                diff = abs(a - b)
                d["cells"][cell] = {"new": a, "old": b, "absdiff": diff, "pass": bool(diff <= TOL)}
                ok_all &= bool(diff <= TOL)
        for c in ("n_pairs_S2uu", "n_pairs_S1", "n_pairs_S3"):
            d[c] = [sm_new[c], sm_old[c]]
            if sm_new[c] != sm_old[c]:
                ok_all = False
                d.setdefault("errors", []).append(f"{c} new {sm_new[c]} != old {sm_old[c]}")
        j = new.merge(old[KEYS + ["readout", "bacc", "n_pairs"]], on=KEYS + ["readout"], suffixes=("", "_old"))
        j = j[np.isfinite(j["bacc"]) & np.isfinite(j["bacc_old"])]
        d["row_max_absdiff"] = {ro: float((g["bacc"] - g["bacc_old"]).abs().max()) for ro, g in j.groupby("readout")}
        d["row_n_compared"] = int(len(j))
        d["row_npairs_mismatch"] = int((j["n_pairs"] != j["n_pairs_old"]).sum())
        if d["row_npairs_mismatch"]:
            ok_all = False
        if m == "mae_vitl16" and ds == "abo":
            d["mae_L24_extra"] = {k: sm_new[k] for k in sm_new if k.startswith(("S2uu_R", "S1_R", "S3_R"))
                                  and not k.split("_")[-1].startswith("f")}
        rep["datasets"][ds] = d
        print(f"[M1] {m}/{ds} {key}: " + "  ".join(f"{k}={v['new']:.4f}/{v['old']:.4f}" for k, v in d["cells"].items())
              + f"  row_max={d['row_max_absdiff']}", flush=True)
    rep["pass"] = bool(ok_all)
    rep["finished"] = time.strftime("%F %T")
    mlib.atomic_write(out / f"{m}.json", json.dumps(rep, indent=1, ensure_ascii=False, default=float))
    (out / (f"{m}.PASS" if ok_all else f"{m}.FAIL")).write_text(time.strftime("%F %T"))
    print(f"[M1] {m}: {'PASS' if ok_all else 'FAIL'}", flush=True)
    return 0 if ok_all else 3


if __name__ == "__main__":
    raise SystemExit(main())
