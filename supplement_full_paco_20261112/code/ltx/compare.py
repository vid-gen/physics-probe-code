#!/usr/bin/env python
"""Acceptance checks for the LTX-2.5 full-PACO / ABO-mass re-run (outputs under OUTPUT_ROOT).

usage: python compare.py <check> [--variant repro|full]   -> writes RES/compare/<check>[_<variant>].json, exit 1 on FAIL
checks: mass_v2f | paco_v2f | paco_v2f_valid4 | mlp_v2f_paco | mass_mlp_v1 | lw_mass_ridge | lw_mass_mlp | lw_paco | lw_paco_mlp
Rules: deterministic readouts (ridge / LDA / logistic / cosine / material MLP, CUBLAS deterministic) must reproduce the
previous numbers to <= 1e-6 (TOL); the batched mass MLP (dropout masks not seeded) is reported, not gated.
Sample lists: compare sorted records; "full" runs must equal DINOv3-L and MAE-L exactly.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
RUN = Path(os.environ["OUTPUT_ROOT"])
RES = RUN / "results/ltx25_22b"
FEAT = RUN / "features/ltx25_22b"
V = ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair"
DV2 = Path(os.environ["PROBE_REPO"]) / "results/v2_fair"
T1 = ROOT / "paper_runs_20261105/results"
LW = ROOT / "paper_runs_20261106_layerwise/results"
UNION = Path(os.environ["PROBE_REPO"]) / "data/manifests/material_invalid_union_v2.json"
CANON = Path(os.environ.get("CANON_ROOT", os.path.join(os.environ["DATA_ROOT"], "canon"))) / "features/material_pair/paco/vitl16/index.parquet"
COV = RUN / "ltx/checks/coverage/paco_ltx_coverage.parquet"
TOL = 1e-6
SKIP_COLS = {"seconds", "store_path", "cand_order", "final_readout_seconds", "elapsed_sec", "elapsed_s"}


def sorted_records(lines):
    return tuple(sorted(map(str, lines)))


FROZEN_REPORT_ONLY = ("auroc", "val_auroc")


def num_diff(a: pd.DataFrame, b: pd.DataFrame, keys, report_only=()):
    a, b = a.copy(), b.copy()
    for k in keys:
        a[k] = a[k].astype(str); b[k] = b[k].astype(str)
    m = a.merge(b, on=keys, how="outer", suffixes=("_n", "_o"), indicator=True)
    out = {"n_new": len(a), "n_old": len(b), "n_unmatched": int((m["_merge"] != "both").sum()), "max_abs_diff": 0.0,
           "worst_col": None, "nonnumeric_mismatch": [], "per_col_max_abs_diff": {}, "report_only_max_abs_diff": {}}
    m = m[m["_merge"] == "both"]
    for c in a.columns:
        if c in keys or c in SKIP_COLS or c + "_o" not in m:
            continue
        x, y = m[c + "_n"], m[c + "_o"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xx, yy = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xx) & np.isnan(yy)
            d = np.where(both_nan, 0.0, np.abs(xx - yy))
            d = np.where(np.isnan(d), np.inf, d)
            dm = float(d.max()) if d.size else 0.0
            if dm > 0:
                out["per_col_max_abs_diff"][c] = dm
            if c in report_only:
                out["report_only_max_abs_diff"][c] = dm
                continue
            if dm > out["max_abs_diff"]:
                out["max_abs_diff"], out["worst_col"] = dm, c
        else:
            if not (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all():
                out["nonnumeric_mismatch"].append(c)
    out["ok"] = out["n_unmatched"] == 0 and out["max_abs_diff"] <= TOL and not out["nonnumeric_mismatch"]
    return out


def pair_sig(pred: Path, readout=None):
    d = pd.read_parquet(pred)
    if readout is None and "readout" in d:
        readout = sorted(d["readout"].unique())[0]
    if readout is not None and "readout" in d:
        d = d[d["readout"] == readout]
    t = list(zip(d.split_name, d.fold, d.test_kind, d.pair_id, d.image_id_a, d.ann_id_a, d.image_id_b, d.ann_id_b))
    inst = set(zip(d.image_id_a, d.ann_id_a)) | set(zip(d.image_id_b, d.ann_id_b))
    return {"n_pairs": len(t), "pair_records": sorted_records(t), "n_test_instances": len(inst), "test_instance_records": sorted_records(inst)}


def union_keys():
    from mass_probe.v2_fair.readout.invalid_union import load_drop_keys
    drop, head = load_drop_keys(UNION, "paco")
    return set(drop), head["sha256"]


def instance_list(extra_drop=()):
    canon = pd.read_parquet(CANON)
    u, _ = union_keys()
    dk = u | set(extra_drop)
    keys = [(int(a), int(b)) for a, b in zip(canon.image_id, canon.ann_id)]
    used = [k for k in keys if k not in dk]
    return {"n_instances": len(used), "instance_records": sorted_records(used)}


def old_ltx_extra():
    c = pd.read_parquet(COV)
    u, _ = union_keys()
    return [(int(a), int(b)) for a, b, nh, e in zip(c.image_id, c.ann_id, c.n_hard, c.error) if nh == 0 and e == "" and (int(a), int(b)) not in u]


def _pred_diff(pn: Path, po: Path):
    """per test pair: binary prediction must be identical, score within TOL."""
    a, b = pd.read_parquet(pn), pd.read_parquet(po)
    k = ["readout", "split_name", "fold", "test_kind", "pair_id"]
    m = a.merge(b, on=k, suffixes=("_n", "_o"), how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    d = float(np.abs(both.score_n - both.score_o).max()) if len(both) else 0.0
    out = {"n_new": len(a), "n_old": len(b), "n_unmatched": int((m["_merge"] != "both").sum()),
           "n_pred_differ": int((both.pred_n != both.pred_o).sum()), "score_max_abs_diff": d}
    out["ok"] = out["n_unmatched"] == 0 and out["n_pred_differ"] == 0 and d <= TOL
    return out


def material_summary(met: pd.DataFrame, readout):
    m = met[(met["readout"] == readout) & (met["group"] == "all")]
    s1 = m[m.split_name == "S1"]["bacc"]
    uu = m[(m.split_name.isin(["S2_f0", "S2_f1", "S2_f2"])) & (m.test_kind == "unseen_unseen")]["bacc"]
    s3 = m[m.split_name == "S3"]["bacc"]
    return {"seen_S1": float(s1.iloc[0]) if len(s1) else None, "unseen_S2uu_mean": float(uu.mean()) if len(uu) else None,
            "same_category_S3": float(s3.iloc[0]) if len(s3) else None}


def write(name, res):
    d = RES / "compare"; d.mkdir(parents=True, exist_ok=True)
    res["PASS"] = bool(res.get("PASS", True))
    if not res["PASS"]:
        for k, v in res.items():
            if isinstance(v, dict) and v.get("ok") is False:
                print(f"[compare {name}] FAIL {k}: {json.dumps(v, default=str)[:600]}", flush=True)
    (d / f"{name}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"check": name, "PASS": res["PASS"]}), flush=True)
    return 0 if res["PASS"] else 1


def mass_v2f(_v):
    new = RES / "v2f_mass/mass136/ltx25_22b"; old = V / "mass136/ltx25_22b"
    r = {"candidates": num_diff(pd.read_csv(new / "candidates.csv"), pd.read_csv(old / "candidates.csv"), ["key"])}
    sn, so = json.loads((new / "selected.json").read_text()), json.loads((old / "selected.json").read_text())
    r["selected_new"], r["selected_old"] = sn["selected_key"], so["selected_key"]
    k = sn["selected_key"]
    pn = pd.read_parquet(new / f"keys/{k}/predictions_per_image.parquet")
    po = pd.read_parquet(old / f"keys/{so['selected_key']}/predictions_per_image.parquet")
    kc = ["protocol", "condition", "row_id"]
    r["predictions"] = num_diff(pn, po, kc)
    sig = lambda d: sorted_records(zip(d.protocol, d.row_id, d.image_id))
    r["samples"] = {"ltx_new": sig(pn), "ltx_old": sig(po)}
    for m in ("dinov3_vitl16", "mae_vitl16"):
        sm = json.loads((DV2 / f"mass136/{m}/selected.json").read_text())["selected_key"]
        r["samples"][m] = sig(pd.read_parquet(DV2 / f"mass136/{m}/keys/{sm}/predictions_per_image.parquet"))
    rs = json.loads((new / f"keys/{k}/run_summary.json").read_text())
    r["n_train_val_test"] = [rs.get("n_train"), rs.get("n_val"), rs.get("n_test")]
    r["counts_by_protocol"] = pn.groupby("protocol").size().to_dict()
    ss = r["samples"]
    r["PASS"] = (r["candidates"]["ok"] and r["predictions"]["ok"] and r["selected_new"] == r["selected_old"]
                 and len({ss["ltx_new"], ss["ltx_old"], ss["dinov3_vitl16"], ss["mae_vitl16"]}) == 1)
    return write("mass_v2f", r)


def paco_v2f(v):
    new = RES / f"v2f_paco_{v}/material/paco/ltx25_22b"
    sn = json.loads((new / "summary.json").read_text())
    r = {"variant": v, "selected_key": sn["selected_key"], "pair_set_differs": sn["pair_set_differs"],
         "n_extra_dropped_own_invalid": sn["n_extra_dropped_own_invalid"], "n_own_invalid": sn["n_own_invalid"],
         "union_sha256": sn["union_sha256"]}
    met = pd.read_csv(new / "metrics.csv")
    r["summary"] = {ro: material_summary(met, ro) for ro in ("R3", "R1", "R0")}
    r["pairs"] = {"ltx_new": pair_sig(new / "predictions.parquet")}
    if v == "repro":
        old = V / "material/paco/ltx25_22b"
        r["candidates"] = num_diff(pd.read_csv(new / "candidates.csv"), pd.read_csv(old / "candidates.csv"), ["key"])
        kc = ["split_name", "fold", "test_kind", "group", "readout"]
        r["metrics_final"] = num_diff(met, pd.read_csv(old / "metrics.csv"), kc, FROZEN_REPORT_ONLY)
        r["metrics_R3_allkeys"] = num_diff(pd.read_csv(new / "metrics_R3_allkeys.csv"), pd.read_csv(old / "metrics_R3_allkeys.csv"), ["key"] + kc, FROZEN_REPORT_ONLY)
        r["test_predictions"] = _pred_diff(new / "predictions.parquet", old / "predictions.parquet")
        r["pairs"]["ltx_old"] = pair_sig(old / "predictions.parquet")
        r["instances"] = {"ltx_new": instance_list(old_ltx_extra()), "note": "old subset = canon - union - 9287 own zero-hard"}
        so = json.loads((old / "summary.json").read_text())
        r["PASS"] = (r["candidates"]["ok"] and r["metrics_final"]["ok"] and r["metrics_R3_allkeys"]["ok"]
                     and r["test_predictions"]["ok"] and r["pairs"]["ltx_new"] == r["pairs"]["ltx_old"] and sn["selected_key"] == so["selected_key"]
                     and sn["n_extra_dropped_own_invalid"] == so["n_extra_dropped_own_invalid"])
    else:
        for m in ("dinov3_vitl16", "mae_vitl16"):
            r["pairs"][m] = pair_sig(DV2 / f"material/paco/{m}/predictions.parquet")
            sm = json.loads((DV2 / f"material/paco/{m}/summary.json").read_text())
            assert sm["n_extra_dropped_own_invalid"] == 0, m
        r["instances"] = {"ltx_new": instance_list(()), "dinov3_vitl16": instance_list(()), "mae_vitl16": instance_list(()),
                          "note": "all three: canon - frozen union (688), no own-invalid extra drops (checked in summary.json)"}
        fb = RES / f"v2f_paco_{v}/fallback/fallback_summary_paco.json"
        r["fallback"] = json.loads(fb.read_text()) if fb.is_file() else None
        p = r["pairs"]
        r["PASS"] = (not sn["pair_set_differs"] and sn["n_extra_dropped_own_invalid"] == 0
                     and p["ltx_new"]["pair_records"] == p["dinov3_vitl16"]["pair_records"] == p["mae_vitl16"]["pair_records"])
    return write(f"paco_v2f_{v}", r)


def paco_v2f_valid4(_v):
    """Sensitivity table '>= 4 patches with >= 50 % coverage': original rule, NO fallback."""
    new = RES / "v2f_paco_valid4/material/paco/ltx25_22b"; old = V / "valid4/material/paco/ltx25_22b"
    sn, so = json.loads((new / "summary.json").read_text()), json.loads((old / "summary.json").read_text())
    kc = ["split_name", "fold", "test_kind", "group", "readout"]
    met = pd.read_csv(new / "metrics.csv")
    r = {"selected_key": sn["selected_key"], "selected_old": so["selected_key"], "min_hard": sn["min_hard"],
         "pair_set_differs": sn["pair_set_differs"], "n_own_invalid": sn["n_own_invalid"],
         "n_extra_dropped_own_invalid": sn["n_extra_dropped_own_invalid"], "union_n_drop": sn["drop"],
         "summary": {"R3": material_summary(met, "R3")},
         "candidates": num_diff(pd.read_csv(new / "candidates.csv"), pd.read_csv(old / "candidates.csv"), ["key"]),
         "metrics_final": num_diff(met, pd.read_csv(old / "metrics.csv"), kc, FROZEN_REPORT_ONLY),
         "test_predictions": _pred_diff(new / "predictions.parquet", old / "predictions.parquet"),
         "pairs": {"ltx_new": pair_sig(new / "predictions.parquet"), "ltx_old": pair_sig(old / "predictions.parquet"),
                   "dinov3_vitl16": pair_sig(DV2 / "valid4/material/paco/dinov3_vitl16/predictions.parquet"),
                   "mae_vitl16": pair_sig(DV2 / "valid4/material/paco/mae_vitl16/predictions.parquet")}}
    from mass_probe.v2_fair.readout.invalid_union import load_drop_keys
    drop4, _h = load_drop_keys(Path(os.environ["PROBE_REPO"]) / "data/manifests/material_invalid_union_v2_valid4.json", "paco")
    n_can = len(pd.read_parquet(CANON))
    r["n_instances"] = {"dinov3_mae": n_can - len(drop4), "ltx": n_can - len(drop4) - sn["n_extra_dropped_own_invalid"]}
    r["PASS"] = (r["candidates"]["ok"] and r["metrics_final"]["ok"] and r["test_predictions"]["ok"]
                 and r["pairs"]["ltx_new"] == r["pairs"]["ltx_old"]
                 and sn["n_extra_dropped_own_invalid"] == so["n_extra_dropped_own_invalid"])
    return write("paco_v2f_valid4", r)


def _mlp_units(base: Path, key):
    met, pre = [], []
    for sp in ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3"):
        d = base / key / sp
        met.append(pd.read_csv(d / "metrics.csv")); pre.append(d / "predictions.parquet")
    return pd.concat(met, ignore_index=True), pre


def _pairs_multi(paths):
    ds = [pd.read_parquet(p) for p in paths]
    d = pd.concat(ds, ignore_index=True)
    tmp = RES / "compare/_tmp_pairs.parquet"; tmp.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(tmp, index=False)
    s = pair_sig(tmp); tmp.unlink()
    return s


def mlp_v2f_paco(v):
    base = RES / f"mlp_v2f_paco_{v}/results/paco_material/ltx25_22b/mlp"
    key = json.loads((RES / f"v2f_paco_{v}/material/paco/ltx25_22b/selected.json").read_text())["selected_key"] if v == "full" else "L29_s0.420"
    met, pre = _mlp_units(base, key)
    kc = ["split_name", "fold", "test_kind", "group", "readout"]
    r = {"variant": v, "key": key, "summary_R4": material_summary(met, "R4"), "pairs": {"ltx_new": _pairs_multi(pre)}}
    if v == "repro":
        om, op = _mlp_units(T1 / "A_material_mlp/paco/ltx25_22b", "L29_s0.420")
        r["metrics"] = num_diff(met.drop(columns=["key"]), om.drop(columns=["key"]), kc)
        r["pairs"]["ltx_old"] = _pairs_multi(op)
        r["old_summary_R4"] = material_summary(om, "R4")
        r["PASS"] = r["metrics"]["ok"] and r["pairs"]["ltx_new"] == r["pairs"]["ltx_old"]
    else:
        dm, dp = _mlp_units(T1 / "A_material_mlp/paco/dinov3_vitl16", "L24")
        r["pairs"]["dinov3_vitl16_prev_mlp"] = _pairs_multi(dp)
        mae = ROOT / "release_image_encoders/material_mlp/mlp/paco/mae_vitl16"
        mp = sorted(mae.glob("*/predictions.parquet"))
        r["pairs"]["mae_vitl16_release"] = _pairs_multi(mp) if mp else "no predictions.parquet found"
        r["PASS"] = r["pairs"]["ltx_new"]["pair_records"] == r["pairs"]["dinov3_vitl16_prev_mlp"]["pair_records"]
        if isinstance(r["pairs"]["mae_vitl16_release"], dict):
            r["PASS"] = r["PASS"] and r["pairs"]["mae_vitl16_release"]["pair_records"] == r["pairs"]["ltx_new"]["pair_records"]
    return write(f"mlp_v2f_paco_{v}", r)


def mass_mlp_v1(_v):
    sel = json.loads((RES / "v2f_mass/mass136/ltx25_22b/selected.json").read_text())["selected_key"]
    new = RES / f"mlp_mass_v1/ltx25_22b__{sel}"; old = T1 / "A_mass_mlp/ltx25_22b__L29_s0.420"
    r = {"key": sel, "a_summary_new": json.loads((new / "a_summary.json").read_text()),
         "a_summary_old": json.loads((old / "a_summary.json").read_text())}
    r["metrics_pooled"] = num_diff(pd.read_csv(new / "metrics_pooled.csv"), pd.read_csv(old / "metrics_pooled.csv"), ["variant", "protocol"])
    pn, po = pd.read_parquet(new / "predictions_per_image.parquet"), pd.read_parquet(old / "predictions_per_image.parquet")
    sig = lambda d: sorted_records(zip(*(d[c] for c in [c for c in ("protocol", "row_id", "image_id") if c in d])))
    dn = pd.read_parquet(T1 / "A_mass_mlp/dinov3_vitl16__L24/predictions_per_image.parquet")
    r["samples"] = {"ltx_new": sig(pn), "ltx_old": sig(po), "dinov3_vitl16": sig(dn)}
    r["PASS"] = r["metrics_pooled"]["ok"] and len(set(r["samples"].values())) == 1
    return write("mass_mlp_v1", r)


def lw_mass_ridge(_v):
    new = RES / "lw_mass/results/abo_mass/ltx25_22b/ridge/mass136/ltx25_22b"
    old = LW / "abo_mass/ltx25_22b/ridge/mass136/ltx25_22b"
    r = {"candidates": num_diff(pd.read_csv(new / "candidates.csv"), pd.read_csv(old / "candidates.csv"), ["key"])}
    r["selected_new"] = json.loads((new / "selected.json").read_text())["selected_key"]
    r["selected_old"] = json.loads((old / "selected.json").read_text())["selected_key"]
    r["PASS"] = r["candidates"]["ok"] and r["selected_new"] == r["selected_old"]
    return write("lw_mass_ridge", r)


def lw_mass_mlp(_v):
    new = RES / "lw_mass/results/abo_mass/ltx25_22b"; old = LW / "abo_mass/ltx25_22b"
    rows = []
    for sub in ("mlp", "mlp_full"):
        for d in sorted((new / sub).glob("*/metrics.json")):
            o = old / sub / d.parent.name / "metrics.json"
            jn = json.loads(d.read_text()); jo = json.loads(o.read_text()) if o.is_file() else {}
            g = lambda j, *p: (lambda x: x)(j.get(p[0], {}).get(p[1]) if len(p) == 2 else j.get(p[0]))
            rows.append({"sub": sub, "key": d.parent.name, "val_new": jn.get("val_mae_log2_in_domain"), "val_old": jo.get("val_mae_log2_in_domain"),
                         "id_test_new": g(jn, "in_domain_test", "mae_log2"), "id_test_old": g(jo, "in_domain_test", "mae_log2"),
                         "loco_new": g(jn, "loco", "mae_log2"), "loco_old": g(jo, "loco", "mae_log2")})
    df = pd.DataFrame(rows)
    for c in ("val", "id_test", "loco"):
        df[f"d_{c}"] = (df[f"{c}_new"].astype(float) - df[f"{c}_old"].astype(float)).abs()
    df.to_csv(RES / "compare/lw_mass_mlp_per_key.csv", index=False)
    bn = json.loads((new / "mlp_best_layer.json").read_text()) if (new / "mlp_best_layer.json").is_file() else {}
    bo = json.loads((old / "mlp_best_layer.json").read_text())
    r = {"n_keys": int(len(df)), "max_abs_diff": {c: float(df[f"d_{c}"].max()) for c in ("val", "id_test", "loco")},
         "best_new": bn.get("best_key"), "best_old": bo.get("best_key"),
         "note": "batched mass MLP: dropout masks not seeded (layerwise README) -> p=0.3 combos differ 0.003-0.008; reported, not gated",
         "PASS": True}
    return write("lw_mass_mlp", r)


def lw_paco(v):
    new = RES / f"lw_paco_{v}/results/paco_material/ltx25_22b/frozen/material/paco/ltx25_22b"
    sn = json.loads((new / "summary.json").read_text())
    met = pd.read_csv(new / "metrics.csv")
    r = {"variant": v, "selected_key": sn["selected_key"], "pair_set_differs": sn["pair_set_differs"],
         "n_extra_dropped_own_invalid": sn["n_extra_dropped_own_invalid"],
         "summary": {ro: material_summary(met, ro) for ro in ("R3", "R1", "R0")}, "pairs": {"ltx_new": pair_sig(new / "predictions.parquet")}}
    kc = ["split_name", "fold", "test_kind", "group", "readout"]
    if v == "repro":
        old = LW / "paco_material/ltx25_22b/frozen/material/paco/ltx25_22b"
        r["candidates"] = num_diff(pd.read_csv(new / "candidates.csv"), pd.read_csv(old / "candidates.csv"), ["key"])
        r["metrics_final"] = num_diff(met, pd.read_csv(old / "metrics.csv"), kc, FROZEN_REPORT_ONLY)
        r["metrics_R3_allkeys"] = num_diff(pd.read_csv(new / "metrics_R3_allkeys.csv"), pd.read_csv(old / "metrics_R3_allkeys.csv"), ["key"] + kc, FROZEN_REPORT_ONLY)
        r["test_predictions"] = _pred_diff(new / "predictions.parquet", old / "predictions.parquet")
        r["pairs"]["ltx_old"] = pair_sig(old / "predictions.parquet")
        r["PASS"] = (r["candidates"]["ok"] and r["metrics_final"]["ok"] and r["metrics_R3_allkeys"]["ok"]
                     and r["test_predictions"]["ok"] and r["pairs"]["ltx_new"] == r["pairs"]["ltx_old"])
    else:
        dd = LW / "paco_material/dinov3_vitl16/frozen/material/paco/dinov3_vitl16"
        r["pairs"]["dinov3_vitl16_layerwise"] = pair_sig(dd / "predictions.parquet")
        r["pairs"]["dinov3_vitl16_v2f"] = pair_sig(DV2 / "material/paco/dinov3_vitl16/predictions.parquet")
        r["PASS"] = (not sn["pair_set_differs"] and r["pairs"]["ltx_new"]["pair_records"] == r["pairs"]["dinov3_vitl16_layerwise"]["pair_records"])
    return write(f"lw_paco_{v}", r)


def lw_paco_mlp(v):
    base = RES / f"lw_paco_{v}/results/paco_material/ltx25_22b/mlp"
    keys = sorted(p.name for p in base.iterdir() if p.is_dir())
    r = {"variant": v, "keys": keys, "per_key": {}}
    ok = True
    for k in keys:
        met, pre = _mlp_units(base, k)
        e = {"summary_R4": material_summary(met, "R4")}
        if v == "repro":
            om, _op = _mlp_units(LW / "paco_material/ltx25_22b/mlp", k)
            e["metrics"] = num_diff(met.drop(columns=["key"]), om.drop(columns=["key"]), ["split_name", "fold", "test_kind", "group", "readout"])
            ok &= e["metrics"]["ok"]
        r["per_key"][k] = e
    if v == "full" and keys:
        _m, pre = _mlp_units(base, keys[0])
        _dm, dp = _mlp_units(LW / "paco_material/dinov3_vitl16/mlp", "L23")
        r["pairs"] = {"ltx_new": _pairs_multi(pre), "dinov3_vitl16_layerwise_L23": _pairs_multi(dp)}
        ok &= r["pairs"]["ltx_new"]["pair_records"] == r["pairs"]["dinov3_vitl16_layerwise_L23"]["pair_records"]
    r["PASS"] = bool(ok)
    return write(f"lw_paco_mlp_{v}", r)


def main():
    sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
    ap = argparse.ArgumentParser()
    ap.add_argument("check")
    ap.add_argument("--variant", default="")
    a = ap.parse_args()
    return globals()[a.check](a.variant)


if __name__ == "__main__":
    raise SystemExit(main())
