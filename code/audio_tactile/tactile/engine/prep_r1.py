"""Local copies of the R1 tables with rewritten paths + pair lists for split seeds 0/1/2.

* manifest.parquet / features/index.parquet / vjepa clip_index.parquet: path prefix
  <ORIGINAL_RCT_PREFIX> -> TE/data/rct/extracted, every path
  exists-checked (unique paths).
* splits: copied from SRC and re-generated with touch_probe.splits.make_material_splits
  (must be identical).
* test pairs: scripts/04_make_pairs.py logic (rng = default_rng([split_seed, fold, level_code]),
  frame 0 / seq 1) for split seeds 0, 1, 2; seed 0 compared row-by-row with SRC pairs.
* val pairs: build_pairs on the fold's val materials, rng default_rng([split_seed, fold, 2])
  for both levels (= projection.py VAL_PAIR_RNG_CODE, = scripts/25 rule).
Writes WORK/outputs/R1/... and WORK/outputs/R1/prep_r1_report.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "src"))
from touch_probe.pairs import build_pairs, frame_items, seq_items
from touch_probe.splits import make_material_splits

SRC = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile_original_package_parent/") +
           "touch_encoder")
TE = WORK.parent
OLD = (os.environ.get("ORIGINAL_RCT_PREFIX", ".") + "")
NEW = str(TE / "data" / "rct" / "extracted")
R1 = WORK / "outputs" / "R1"
LEVELS = {"frame": (0, frame_items), "seq": (1, seq_items)}
PAIR_COLS = ["a_id", "b_id", "label", "same_sensor", "same_category7", "fold"]


def rewrite(df: pd.DataFrame, rep: dict, name: str) -> pd.DataFrame:
    df = df.copy()
    cols = [c for c in df.columns if "path" in c]
    n_missing, n_paths = 0, 0
    missing_ex = []
    for c in cols:
        s = df[c].astype(str)
        if not s.str.startswith(OLD).all():
            raise ValueError(f"{name}.{c}: not all paths start with {OLD}")
        df[c] = s.str.replace(OLD, NEW, n=1, regex=False)
        for p in df[c].unique():
            n_paths += 1
            if not os.path.isfile(p):
                n_missing += 1
                if len(missing_ex) < 5:
                    missing_ex.append(p)
    rep[name] = {"rows": len(df), "path_cols": cols, "unique_paths_checked": n_paths,
                 "missing": n_missing, "missing_examples": missing_ex}
    print(name, rep[name], flush=True)
    return df


def main() -> None:
    rep: dict = {}
    (R1 / "features").mkdir(parents=True, exist_ok=True)
    (R1 / "splits").mkdir(parents=True, exist_ok=True)
    (R1 / "pairs").mkdir(parents=True, exist_ok=True)
    (R1 / "pairs_val").mkdir(parents=True, exist_ok=True)
    man = rewrite(pd.read_parquet(SRC / "outputs/R1/manifest.parquet"), rep, "manifest")
    idx = rewrite(pd.read_parquet(SRC / "outputs/R1/features/index.parquet"), rep, "index")
    clip = rewrite(pd.read_parquet(SRC / "outputs/setup_sparsh-vjepa-base/clip_index.parquet"),
                   rep, "vjepa_clip_index")
    if any(rep[k]["missing"] for k in rep):
        raise SystemExit("missing files after path rewrite")
    man.to_parquet(R1 / "manifest.parquet", index=False)
    idx.to_parquet(R1 / "features" / "index.parquet", index=False)
    clip.to_parquet(R1 / "features" / "vjepa_clip_index.parquet", index=False)

    rep["splits"] = {}
    for seed in (0, 1, 2):
        ref = pd.read_parquet(SRC / f"outputs/R1/splits/mat5fold_seed{seed}.parquet")
        new = make_material_splits(man, seed)
        same = ref.reset_index(drop=True).equals(new.reset_index(drop=True))
        rep["splits"][seed] = {"identical_to_src": bool(same), "rows": len(ref)}
        if not same:
            raise SystemExit(f"split seed {seed} regenerated != SRC")
        ref.to_parquet(R1 / "splits" / f"mat5fold_seed{seed}.parquet", index=False)
    print("splits", rep["splits"], flush=True)

    rep["pairs"], summary = [], []
    for seed in (0, 1, 2):
        split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{seed}.parquet")
        for fold in range(5):
            s = split[split.fold == fold]
            test_m = sorted(s.loc[s.role == "test", "material_id"])
            val_m = sorted(s.loc[s.role == "val", "material_id"])
            for level, (code, fn) in LEVELS.items():
                pr = build_pairs(fn(man, test_m), fold, np.random.default_rng([seed, fold, code]))
                out = R1 / "pairs" / f"{level}_seed{seed}_fold{fold}.parquet"
                ent = {"seed": seed, "fold": fold, "level": level, "set": "test", "rows": len(pr)}
                if seed == 0:
                    ref = pd.read_parquet(SRC / f"outputs/R1/pairs/{level}_seed0_fold{fold}.parquet")
                    ok = len(ref) == len(pr) and all(
                        np.array_equal(ref[c].to_numpy(), pr[c].to_numpy()) for c in PAIR_COLS)
                    ent["rowwise_equal_src"] = bool(ok)
                    if not ok:
                        raise SystemExit(f"regenerated seed0 pairs differ: {out.name}")
                if not out.exists():
                    pr.to_parquet(out, index=False)
                rep["pairs"].append(ent)
                vp = build_pairs(fn(man, val_m), fold,
                                 np.random.default_rng([seed, fold, 2]))
                vout = R1 / "pairs_val" / f"{level}_seed{seed}_fold{fold}.parquet"
                if not vout.exists():
                    vp.to_parquet(vout, index=False)
                rep["pairs"].append({"seed": seed, "fold": fold, "level": level, "set": "val",
                                     "rows": len(vp)})
                for st, p in (("test", pr), ("val", vp)):
                    summary.append({"set": st, "level": level, "seed": seed, "fold": fold,
                                    "n_pairs": len(p), "n_pos": int((p.label == 1).sum()),
                                    "pos_same_sensor_frac": float(p[p.label == 1].same_sensor.mean()),
                                    "neg_same_sensor_frac": float(p[p.label == 0].same_sensor.mean())})
    pd.DataFrame(summary).to_csv(R1 / "pairs" / "pairs_summary_all_seeds.csv", index=False)
    (R1 / "prep_r1_report.json").write_text(json.dumps(rep, indent=1))
    print("prep_r1 done", flush=True)


if __name__ == "__main__":
    main()
