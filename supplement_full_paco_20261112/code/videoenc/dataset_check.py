"""Dataset consistency check: compare, entry by entry (after sorting), the instance list actually used by the new model and the
train/val/test pair lists of every split with those of DINOv3 ViT-L/16 and MAE ViT-L/16.
Reference = DINOv3/MAE result directories (summary.json: global drop-set sha, no extra drops; predictions.parquet: actual test pairs)
+ the pair context rebuilt by the same frozen code from the global drop set.
New model = replicates the drop logic of pipeline.run_material_model (global drop set ∪ invalid instances of this model's store
that are not in the drop set).
usage: python dataset_check.py --model m --store <features root containing paco_material/> --results <frozen out-root> --out-dir <dir>
exit code 0 = all equal; 4 = some differ
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
CANON = Path(os.environ.get("CANON_ROOT", str(ROOT / "canon"))) / "features/material_pair/paco/vitl16/index.parquet"
CANON_SHA = "7b2b7193c38e62e4e7f884b39f32fb6eba4b9877ed82107b4b12cfa582c51c2c"
import mass_probe.v2_fair.readout.config as CFG
CFG.MATERIAL_CANON_INDEX["paco"] = str(CANON)
from mass_probe.v2_fair.readout import material as MT
MT.MATERIAL_CANON_INDEX["paco"] = str(CANON)
from mass_probe.v2_fair.readout.invalid_union import load_drop_keys, union_eligibility
from mass_probe.v2_fair.readout.stores import MaterialStore

REFS = {"dinov3_vitl16": [ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair/material/paco/dinov3_vitl16",
                          ROOT / "paper_runs_20261105/results/A_v2f/material/paco/dinov3_vitl16"],
        "mae_vitl16": [ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair/material/paco/mae_vitl16"]}

def sorted_records(lines):
    return sorted(map(str, lines))


def ctx_lists(ctx):
    sid = [f"{int(i)}_{int(a)}" for i, a in zip(ctx.canon.image_id, ctx.canon.ann_id)]
    out = {"pairs_all": []}
    for sp, sd in ctx.splits.items():
        for part, ps in (("train", sd.train), ("val", sd.val)):
            out["pairs_all"] += [f"{sp}|{part}|{sid[a]}|{sid[b]}|{y}" for a, b, y in zip(ps.ia, ps.ib, ps.y)]
        for t in sd.tests:
            out["pairs_all"] += [f"{sp}|test|{t.kind}|{t.group}|{sid[a]}|{sid[b]}|{y}" for a, b, y in zip(t.ia, t.ib, t.y)]
        out.setdefault("r3_train_rows", []).extend(f"{sp}|{sid[r]}" for r in sd.r3_rows)
    out["rows_in_use"] = [sid[r] for r in ctx.rows_in_use()]
    return out

def test_pairs(pred_path):
    p = pd.read_parquet(pred_path)
    p = p[p.readout == "R3"]
    return [f"{s}|{f}|{k}|{pid}" for s, f, k, pid in zip(p.split_name, p.fold, p.test_kind, p.pair_id)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--store", required=True)
    ap.add_argument("--results", required=True); ap.add_argument("--out-dir", required=True); a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    drop, head = load_drop_keys(Path(CFG.INVALID_UNION_PATH), "paco")
    canon = MT.load_canon("paco")
    sid = np.array([f"{int(i)}_{int(x)}" for i, x in zip(canon.image_id, canon.ann_id)])
    rep = {"model": a.model, "union_sha256": head["sha256"], "n_union": len(drop), "n_canon": len(canon)}
    ref_ctx = MT.build_material_context("paco", mode="v2", drop_keys=drop)
    ref = ctx_lists(ref_ctx)
    keep_ref = [s for s, (i, x) in zip(sid, zip(canon.image_id, canon.ann_id)) if (int(i), int(x)) not in drop]
    rep["ref"] = {"n_instances": len(keep_ref), "instance_records": sorted_records(keep_ref), "n_rows_in_use": len(ref["rows_in_use"]),
                  "used_row_records": sorted_records(ref["rows_in_use"]), "n_pairs_all": len(ref["pairs_all"]), "pair_records": sorted_records(ref["pairs_all"]),
                  "training_row_records": sorted_records(ref["r3_train_rows"])}
    rep["ref_results"] = {}
    for m, dirs in REFS.items():
        for d in dirs:
            if not (d / "summary.json").is_file():
                continue
            s = json.loads((d / "summary.json").read_text())
            tp = test_pairs(d / "predictions.parquet")
            rep["ref_results"][str(d)] = {"model": m, "union_sha256": s.get("union_sha256"), "pair_set_differs": s.get("pair_set_differs"),
                                          "n_drop": (s.get("drop") or {}).get("n_drop_instances"), "n_test_pairs_R3": len(tp),
                                          "test_pair_records": sorted_records(tp), "n_pairs_S1": s.get("n_pairs_S1"), "n_pairs_S2uu": s.get("n_pairs_S2uu"),
                                          "n_pairs_S3": s.get("n_pairs_S3")}
    st = MaterialStore.open(a.model, "paco", Path(a.store) / "paco_material" / a.model, canon)
    own_invalid = np.flatnonzero(~st.valid)
    keys = [(int(i), int(x)) for i, x in zip(canon.image_id.to_numpy()[own_invalid], canon.ann_id.to_numpy()[own_invalid])]
    miss = [k for k in keys if k not in drop]
    eligible, why = union_eligibility(a.model, st.meta or {}, "paco")
    new_drop = set(drop) | set(miss)
    new_ctx = MT.build_material_context("paco", mode="v2", drop_keys=new_drop) if miss else ref_ctx
    new = ctx_lists(new_ctx)
    keep_new = [s for s, (i, x) in zip(sid, zip(canon.image_id, canon.ann_id)) if (int(i), int(x)) not in new_drop]
    rd = Path(a.results) / "material/paco" / a.model
    tp_new = test_pairs(rd / "predictions.parquet") if (rd / "predictions.parquet").is_file() else []
    rep["new"] = {"n_own_invalid": int(own_invalid.size), "n_own_invalid_not_in_union": len(miss), "union_eligible": bool(eligible),
                  "own_invalid_not_in_union": [f"{i}_{x}" for i, x in miss],
                  "n_instances": len(keep_new), "instance_records": sorted_records(keep_new), "n_rows_in_use": len(new["rows_in_use"]),
                  "used_row_records": sorted_records(new["rows_in_use"]), "n_pairs_all": len(new["pairs_all"]), "pair_records": sorted_records(new["pairs_all"]),
                  "training_row_records": sorted_records(new["r3_train_rows"]), "n_test_pairs_R3": len(tp_new), "test_pair_records": sorted_records(tp_new)}
    fb_col = None
    try:
        idx = pd.read_parquet(sorted((Path(a.store) / "paco_material" / a.model).glob("*/index.parquet"))[0])
        if "used_fallback" in idx.columns:
            fbm = idx["used_fallback"].to_numpy(bool)
            fb_ids = set(idx.loc[fbm, "sample_id"].astype(str))
            rep["new"]["n_used_fallback_total"] = int(fbm.sum())
            rep["new"]["n_used_fallback_in_used_instances"] = len(fb_ids & set(keep_new))
    except Exception as e:
        rep["new"]["fallback_read_error"] = repr(e)
    eq = {"instances": rep["new"]["instance_records"] == rep["ref"]["instance_records"],
          "rows_in_use": rep["new"]["used_row_records"] == rep["ref"]["used_row_records"],
          "pairs_all": rep["new"]["pair_records"] == rep["ref"]["pair_records"],
          "r3_train_rows": rep["new"]["training_row_records"] == rep["ref"]["training_row_records"]}
    for d, r in rep["ref_results"].items():
        eq[f"test_pairs_vs_{r['model']}@{Path(d).parts[-6] if 'paper_runs' in d else 'frozen_v2_fair'}"] = (r["test_pair_records"] == rep["new"]["test_pair_records"])
    rep["equal"] = eq
    rep["ALL_EQUAL"] = bool(all(eq.values()))
    (out / "dataset_check.json").write_text(json.dumps(rep, indent=1))
    (out / "instances_used.txt").write_text("\n".join(sorted(keep_new)) + "\n")
    print(json.dumps({"ALL_EQUAL": rep["ALL_EQUAL"], "equal": eq, "n_instances": [rep["new"]["n_instances"], rep["ref"]["n_instances"]],
                      "n_test_pairs": [rep["new"]["n_test_pairs_R3"]] + [r["n_test_pairs_R3"] for r in rep["ref_results"].values()],
                      "n_own_invalid_not_in_union": len(miss), "fallback": rep["new"].get("n_used_fallback_in_used_instances")}))
    return 0 if rep["ALL_EQUAL"] else 4

if __name__ == "__main__":
    sys.exit(main())
