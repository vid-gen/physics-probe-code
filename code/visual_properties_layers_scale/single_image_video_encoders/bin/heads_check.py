"""Check saved ridge / R0 / R1 / R3 heads: (a) heads-only rerun predictions == original predictions; (b) replaying the saved
head on the features reproduces the predictions.  Writes <heads>/<model>/<key>/check.json.
usage: python heads_check.py --item video_encoders_single_image --task mass|abo|paco --models a,b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
import numpy as np
import pandas as pd

FROZEN = ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair"
import mass_probe.v2_fair.readout.config as _CFG
for _ds in ("abo", "paco"):
    _CFG.MATERIAL_CANON_INDEX[_ds] = str(Path(os.environ.get("CANON_ROOT", str(ROOT / "canon"))) / f"features/material_pair/{_ds}/vitl16/index.parquet")
TAG = {"mass": "single_frame_mass", "abo": "material_abo", "paco": "material_paco"}


def orig_root(model, task):
    if task != "mass" and model in ("ltx25_22b", "vggt_1b"):
        return FROZEN
    if task != "mass" and model == "cosmos25_2b":
        return Path(os.environ.get("OUTPUT_ROOT", "")) / "generative_sf/work/results/v2_fair"
    return T / "results/single_image_v2f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--models", required=True)
    a = ap.parse_args()
    from mass_probe.v2_fair.readout import save_heads as SH

    heads = T / "results" / a.item / "heads" / TAG[a.task]
    new_root = T / "results/single_image_heads_rerun" / a.item
    bad = 0
    for m in a.models.split(","):
        sub = "mass136" if a.task == "mass" else f"material/{a.task}"
        o, n = orig_root(m, a.task) / sub / m, new_root / sub / m
        so, sn = json.loads((o / "selected.json").read_text()), json.loads((n / "selected.json").read_text())
        key = sn["selected_key"]
        rec = {"model": m, "task": a.task, "key": key, "same_selected_key": so["selected_key"] == key,
               "orig": str(o), "rerun": str(n)}
        if a.task == "mass":
            po = pd.read_parquet(o / "keys" / key / "predictions_per_image.parquet").sort_values(["condition", "row_id"])
            pn = pd.read_parquet(n / "keys" / key / "predictions_per_image.parquet").sort_values(["condition", "row_id"])
            rec["max_abs_diff_rerun_vs_orig"] = float(np.max(np.abs(po.pred_log2.to_numpy() - pn.pred_log2.to_numpy())))
            from mass_probe.v2_fair.readout.stores import MassStore
            ms = MassStore.open(m, T / "features/mass136" / m)
            worst = 0.0
            for cond, g in pn.groupby("condition"):
                X = ms.load(key, g.row_id.to_numpy(np.int64))
                r = SH.replay_ridge(heads / m / key, X, cond if cond != "random_split" else "in_domain_test")
                worst = max(worst, float(np.max(np.abs(r - g.pred_log2.to_numpy()))))
            rec["max_abs_diff_replay_vs_pred"] = worst
        else:
            cols = ["split_name", "readout", "test_kind", "pair_id"]
            po = pd.read_parquet(o / "predictions.parquet").sort_values(cols).reset_index(drop=True)
            pn = pd.read_parquet(n / "predictions.parquet").sort_values(cols).reset_index(drop=True)
            same_pairs = len(po) == len(pn) and (po[cols].values == pn[cols].values).all()
            rec["same_pairs"] = bool(same_pairs)
            rec["max_abs_diff_rerun_vs_orig"] = float(np.max(np.abs(po.score.to_numpy() - pn.score.to_numpy()))) if same_pairs else None
            rec["pred_mismatch_rerun_vs_orig"] = int((po.pred.to_numpy() != pn.pred.to_numpy()).sum()) if same_pairs else None
            try:
                from mass_probe.v2_fair.readout import material as MT
                from mass_probe.v2_fair.readout.config import INVALID_UNION_PATH
                from mass_probe.v2_fair.readout.invalid_union import load_drop_keys
                from mass_probe.v2_fair.readout.stores import MaterialStore
                drop, _h = load_drop_keys(Path(INVALID_UNION_PATH), a.task)
                ctx = MT.build_material_context(a.task, mode="v2", drop_keys=drop)
                st = MaterialStore.open(m, a.task, T / "features" / f"{a.task}_material" / m, ctx.canon, allow_partial=True)
                F = st.load(key)
                t = [tg for tg in ctx.splits["S1"].tests if tg.group == "all"][0]
                worst = {}
                for ro in ("R0", "R1", "R3"):
                    q = pn[(pn.split_name == "S1") & (pn.readout == ro)].set_index("pair_id")
                    ids = t.meta["pair_id"].to_numpy()
                    if not np.isin(ids, q.index.to_numpy()).all() or len(ids) != len(q):
                        raise KeyError("pair set differs (own invalid instances dropped)")
                    s = SH.replay_material(heads / m / key, F, "S1", ro, t.ia, t.ib)
                    worst[ro] = float(np.max(np.abs(np.asarray(s, np.float64) - q.loc[ids, "score"].to_numpy())))
            except Exception as e:
                worst = f"skipped: {e!r}"[:200]
            rec["max_abs_diff_replay_vs_pred_S1"] = worst
        (heads / m / key).mkdir(parents=True, exist_ok=True)
        (heads / m / key / "check.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)
        d = rec.get("max_abs_diff_rerun_vs_orig")
        if not rec["same_selected_key"] or d is None or d > 1e-9:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
