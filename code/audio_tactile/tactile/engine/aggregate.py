"""Concatenate the per-unit rows of <out>/runs/*/seed*/*/ (DONE units only) into
<out>/summary/: metrics.csv, metrics_per_fold.csv, subset_metrics.csv, retrieval.csv,
threshold_analysis.csv, train_summary.csv, paired_comparisons.csv, subset_contrasts.csv,
units.csv. Column names as in the original outputs/R2 files (+ split_seed, config).
Paired comparisons / contrasts use the saved bootstrap replicates (same count matrix), exactly
as scripts/22 diff_rows. Pure CPU, small."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_NAMES = ["auroc", "ap", "eer", "fpr_at_tpr90", "cohen_d", "acc_best", "bal_acc_best",
                "mean_pos", "mean_neg"]
DIFF_METRICS = ["auroc", "ap", "eer", "fpr_at_tpr90", "cohen_d", "bal_acc_best"]
COMPARISONS = [("P1supcon", "P0"), ("P1pair", "P0"), ("P1supcon", "P1pair")]
SUBSET_CONTRASTS = [("pos_cross_sensor", "pos_same_sensor"),
                    ("neg_same_category7", "neg_diff_category7")]
METHOD_ORDER = {"P0": 0, "P1supcon": 1, "P1pair": 2}


def write(df: pd.DataFrame, p: Path):
    tmp = p.with_name("." + p.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def diff_rows(ra, rb, sub_a, sub_b, base):
    mi = {m: i for i, m in enumerate(METRIC_NAMES)}
    out = []
    for m in DIFF_METRICS:
        i = mi[m]
        d = ra[f"reps_{sub_a}"][:, i] - rb[f"reps_{sub_b}"][:, i]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        va, vb = ra[f"point_{sub_a}"][i], rb[f"point_{sub_b}"][i]
        out.append({**base, "metric": m, "value_a": va, "value_b": vb, "diff": va - vb,
                    "diff_ci_low": lo, "diff_ci_high": hi,
                    "p_boot_diff_le_0": float(np.mean(d <= 0))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    units = sorted(p.parent for p in a.out.glob("runs/*/seed*/*/DONE.json"))
    sdir = a.out / "summary"
    sdir.mkdir(exist_ok=True)
    tabs = {k: [] for k in ("metrics", "subset", "per_fold", "retrieval", "threshold", "train")}
    unit_rows = []
    for u in units:
        d = json.loads((u / "DONE.json").read_text())
        unit_rows.append({k: d[k] for k in ("config", "enc", "pool", "method", "split_seed",
                                            "seconds", "host", "device", "time")})
        for k in tabs:
            f = u / f"rows_{k}.csv"
            if f.exists() and f.stat().st_size > 1:
                try:
                    tabs[k].append(pd.read_csv(f))
                except pd.errors.EmptyDataError:
                    pass
    names = {"metrics": "metrics.csv", "subset": "subset_metrics.csv",
             "per_fold": "metrics_per_fold.csv", "retrieval": "retrieval.csv",
             "threshold": "threshold_analysis.csv", "train": "train_summary.csv"}
    for k, parts in tabs.items():
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(df) and "method" in df:
            df["_o"] = df.method.map(METHOD_ORDER)
            keys = [c for c in ("_o", "config", "level", "split_seed", "subset", "fold", "row_type")
                    if c in df.columns]
            df = df.sort_values(keys, kind="mergesort").drop(columns="_o")
        write(df, sdir / names[k])
    write(pd.DataFrame(unit_rows), sdir / "units.csv")

    boot = {}
    for u in units:
        cfg, seed, meth = u.parts[-3], int(u.parts[-2][4:]), u.parts[-1]
        for lv in ("frame", "seq"):
            f = u / f"boot_{lv}.npz"
            if f.exists():
                boot[(cfg, seed, meth, lv)] = f
    meta = {u.parts[-3]: json.loads((u / "DONE.json").read_text()) for u in units}
    comp, con = [], []
    for (cfg, seed, meth, lv), f in sorted(boot.items()):
        ra = dict(np.load(f, allow_pickle=False))
        base = {"config": cfg, "enc": meta[cfg]["enc"], "pool": meta[cfg]["pool"], "seed": seed,
                "split_seed": seed}
        for x, y in COMPARISONS:
            if meth != x or (cfg, seed, y, lv) not in boot:
                continue
            rb = dict(np.load(boot[(cfg, seed, y, lv)], allow_pickle=False))
            if str(ra["pairs_hash"]) != str(rb["pairs_hash"]):
                raise ValueError(f"{cfg} {seed} {lv}: different pair sets")
            comp += diff_rows(ra, rb, "all", "all", {**base, "level": lv, "a": x, "b": y})
        for x, y in SUBSET_CONTRASTS:
            con += diff_rows(ra, ra, x, y, {**base, "method": meth, "level": lv, "a": x, "b": y})
        if lv == "seq" and (cfg, seed, meth, "frame") in boot:
            rf = dict(np.load(boot[(cfg, seed, meth, "frame")], allow_pickle=False))
            if not np.array_equal(ra["materials"], rf["materials"]):
                raise ValueError("seq/frame material lists differ")
            con += diff_rows(ra, rf, "all", "all", {**base, "method": meth, "level": "seq-frame",
                                                    "a": "seq", "b": "frame"})
    write(pd.DataFrame(comp), sdir / "paired_comparisons.csv")
    write(pd.DataFrame(con), sdir / "subset_contrasts.csv")
    print(f"aggregated {len(units)} units -> {sdir}")


if __name__ == "__main__":
    main()
