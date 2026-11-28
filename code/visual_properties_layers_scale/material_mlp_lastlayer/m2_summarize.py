#!/usr/bin/env python
"""Summarise the material MLP run: $M/summary/material_lastlayer_mlp.csv (dataset, model, layer, split, readout, balanced_accuracy, n_pairs),
per-model merged metrics.csv / hyperparams_per_split.csv, pilot vs. old R4 comparison pilot_vs_old_R4.csv, progress progress.txt.
Can be run at any time (summarises finished units only); returns 0 when all 24 (dataset, model) x 6 splits are done and all feature checks passed, else 1.
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib
from mlib import MT, S2_UU_FOLDS

OUT = mlib.M / "summary"
DSN = {"abo": "ABO", "paco": "PACO"}
SPLIT_CN = [("S1", "seen materials"), ("S2uu", "unseen materials"), ("S3", "same-category pairs")]
RO_CN = {"R4": "MLP", "R0": "cosine", "R1": "logistic regression", "R3": "LDA"}
OLD_NAME = {"dinov3_vitl16": "vitl16", "qwen25vl_7b_vision": "qwen25vl_7b_vision"}


def rows_from(sm, ds, model, key, ro):
    out = []
    for sp, cn in SPLIT_CN:
        v = sm[f"S2uu_{ro}_mean"] if sp == "S2uu" else sm[f"{sp}_{ro}_bacc"]
        out.append({"dataset": DSN[ds], "model": model, "layer": key, "split": cn, "readout": RO_CN[ro],
                    "balanced_accuracy": v, "n_pairs": sm[f"n_pairs_{sp}"]})
    return out


def old_r4(ds, model):
    p = f"results/material_pair_mlp_head/{ds}/{OLD_NAME[model]}/metrics.csv"
    txt = subprocess.run(["git", "-C", str(mlib.C_REPO), "show", f"HEAD:{p}"], capture_output=True, text=True, check=True).stdout
    d = pd.read_csv(io.StringIO(txt))
    d = d[d["readout"] == "R4"]
    if "group" in d.columns:
        d = d[d["group"].fillna("all") == "all"]
    return d


def cells(d, ds):
    def one(split, kind):
        q = d[(d["split_name"] == split) & (d["test_kind"] == kind)]
        return float(q["bacc"].iloc[0]) if len(q) else np.nan
    return {"seen materials (S1)": one("S1", "na"),
            "unseen materials (S2uu mean)": float(np.nanmean([one(f"S2_f{k}", "unseen_unseen") for k in S2_UU_FOLDS[ds]])),
            "same-category pairs (S3)": one("S3", "na"),
            "S2 seen-seen mean": float(np.nanmean([one(f"S2_f{k}", "seen_seen") for k in range(4)]))}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, prog, failed, complete = [], [], [], True
    for m in mlib.ORDER:
        if not (mlib.M / "m1" / f"{m}.PASS").is_file():
            complete = False
        for ds in mlib.DATASETS:
            dirs = [mlib.M / "mlp" / ds / m / sp for sp in mlib.SPLITS]
            done = [d for d in dirs if (d / "DONE").is_file()]
            failed += [str(d) for d in dirs if (d / "FAILED").is_file()]
            prog.append(f"{ds:5s} {m:28s} {len(done)}/6" + ("  M1 PASS" if (mlib.M / "m1" / f"{m}.PASS").is_file() else ""))
            if len(done) < 6:
                complete = False
                continue
            met = pd.concat([pd.read_csv(d / "metrics.csv") for d in dirs], ignore_index=True)
            hp = pd.concat([pd.read_csv(d / "hyperparams.csv") for d in dirs], ignore_index=True)
            met.to_csv(mlib.M / "mlp" / ds / m / "metrics.csv", index=False)
            hp.to_csv(mlib.M / "mlp" / ds / m / "hyperparams_per_split.csv", index=False)
            sm = MT.summarize_key(met, ds, S2_UU_FOLDS[ds])
            rows += rows_from(sm, ds, m, met["key"].iloc[0], "R4")
    p = mlib.M / "m1" / "mae_vitl16_abo_metrics.csv"
    if p.is_file():
        met = pd.read_csv(p)
        sm = MT.summarize_key(met, "abo", S2_UU_FOLDS["abo"])
        for ro in ("R0", "R1"):
            rows += rows_from(sm, "abo", "mae_vitl16", met["key"].iloc[0], ro)
    else:
        complete = False
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "material_lastlayer_mlp.csv", index=False)
    pil = []
    for m in OLD_NAME:
        for ds in mlib.DATASETS:
            f = mlib.M / "mlp" / ds / m / "metrics.csv"
            if not all((mlib.M / "mlp" / ds / m / sp / "DONE").is_file() for sp in mlib.SPLITS):
                continue
            new = pd.read_csv(f)
            new = new[new["group"] == "all"]
            a, b = cells(new, ds), cells(old_r4(ds, m), ds)
            r3 = pd.read_csv(mlib.M / "m1" / f"{m}_{ds}_metrics.csv")
            c = cells(r3[(r3["readout"] == "R3") & (r3["group"] == "all")], ds)
            for k in a:
                pil.append({"dataset": DSN[ds], "model": m, "metric": k, "new_MLP(v2)": a[k], "old_R4(v1)": b[k],
                            "diff(new-old)": a[k] - b[k], "v2 LDA(last layer)": c[k], "new_MLP-LDA": a[k] - c[k]})
    if pil:
        pd.DataFrame(pil).to_csv(OUT / "pilot_vs_old_R4.csv", index=False)
    txt = "\n".join(prog) + f"\nfailed units: {failed}\ncomplete: {complete and not failed}\n"
    (OUT / "progress.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if (complete and not failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
