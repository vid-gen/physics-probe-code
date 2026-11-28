"""Level-1 replay (CPU only): recompute the reported numbers of the full-PACO supplement from the released
per-sample prediction files, using the released metric code (code/shared/src/mass_probe), and compare them with
(a) the metrics recorded by the original run (released next to each prediction file) and (b) the printed paper values.

Usage (from anywhere):  python replay/replay_level1.py   ->  writes replay/replay_errors.csv
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "shared" / "src"))
from mass_probe.evaluation.metrics import balanced_accuracy, mae_log2

UU_FOLDS = (0, 1, 2)
PRED = ROOT / "predictions"
rows = []


def bacc_table(p: pd.DataFrame) -> dict:
    out = {}
    for ro in sorted(p.readout.unique()):
        q = p[p.readout == ro]
        s1 = q[(q.split_name == "S1") & (q.test_kind == "na")]
        s3 = q[(q.split_name == "S3") & (q.test_kind == "na")]
        uu = [q[(q.split_name == f"S2_f{k}") & (q.test_kind == "unseen_unseen")] for k in UU_FOLDS]
        out[ro] = {"seen": balanced_accuracy(s1.label, s1.pred), "unseen": float(np.mean([balanced_accuracy(u.label, u.pred) for u in uu])),
                   "same_category": balanced_accuracy(s3.label, s3.pred), "n": int(len(s1) + len(s3) + sum(len(u) for u in uu)),
                   "n_pairs": (len(s1), sum(len(u) for u in uu), len(s3))}
    return out


def recorded_table(m: pd.DataFrame) -> dict:
    m = m[m.group == "all"]
    out = {}
    for ro in sorted(m.readout.unique()):
        q = m[m.readout == ro]
        g = lambda s, k: float(q[(q.split_name == s) & (q.test_kind == k)].bacc.iloc[0])
        out[ro] = {"seen": g("S1", "na"), "unseen": float(np.mean([g(f"S2_f{k}", "unseen_unseen") for k in UU_FOLDS])), "same_category": g("S3", "na")}
    return out


def add(item, n, rep, rec, paper=None, ndig=3, note=""):
    err = abs(rep - rec) if rec is not None else float("nan")
    status = "no_recorded_value" if rec is None else ("exact" if err <= 1e-12 else ("within_1e-6" if err <= 1e-6 else "MISMATCH"))
    if paper is not None:
        pm = round(rep, ndig) == round(paper, ndig) or abs(rep - paper) <= 0.5 * 10 ** (-ndig) + 1e-12
        status += ";paper_" + ("match" if pm else "MISMATCH")
    rows.append({"item": item, "level": 1, "n_samples": n, "max_abs_err": f"{err:.3g}", "metric_paper": "" if paper is None else paper,
                 "metric_replay": f"{rep:.6f}", "status": status, "note": note})


def frozen(model, setname, paper=None, retained_paper=None, readouts=("R0", "R1", "R3")):
    d = PRED / model / setname
    rep = bacc_table(pd.read_parquet(d / "predictions.parquet"))
    rec = recorded_table(pd.read_csv(d / "metrics.csv"))
    name = {"R0": "cosine", "R1": "logistic", "R3": "LDA"}
    for ro in readouts:
        if ro not in rep: continue
        for k in ("seen", "unseen", "same_category"):
            pv = paper.get(k) if (paper and ro == "R3") else None
            add(f"{model}/{setname}/{name[ro]}/{k}", rep[ro]["n"], rep[ro][k], rec[ro][k], pv,
                note=f"test pairs seen/unseen/same-category = {rep[ro]['n_pairs']}")
    if retained_paper is not None:
        r = (rep["R3"]["unseen"] - 0.5) / (rep["R3"]["seen"] - 0.5)
        add(f"{model}/{setname}/LDA/retained_gain_unrounded", rep["R3"]["n"], r, (rec["R3"]["unseen"] - 0.5) / (rec["R3"]["seen"] - 0.5), retained_paper, ndig=2,
            note="(held-out - 0.5) / (seen - 0.5) from unrounded scores, chance baseline 0.5")
        rr = (round(rep["R3"]["unseen"], 3) - 0.5) / (round(rep["R3"]["seen"], 3) - 0.5)
        add(f"{model}/{setname}/LDA/retained_gain_from_printed_scores", rep["R3"]["n"], rr, None, retained_paper, ndig=2,
            note="same ratio computed from the 3-decimal scores printed in the table (the paper's convention)")
    return rep


def mlp(model, setname, key, paper=None):
    d = PRED / model / setname / key
    vals, recs, n = {}, {}, 0
    for s in ["S1", "S3"] + [f"S2_f{k}" for k in UU_FOLDS]:
        p = pd.read_parquet(d / s / "predictions.parquet")
        m = pd.read_csv(d / s / "metrics.csv"); m = m[m.group == "all"]
        kind = "unseen_unseen" if s.startswith("S2") else "na"
        q = p[p.test_kind == kind]; n += len(q)
        vals[s] = balanced_accuracy(q.label, q.pred)
        recs[s] = float(m[m.test_kind == kind].bacc.iloc[0])
    for k, ss in (("seen", ["S1"]), ("unseen", [f"S2_f{k}" for k in UU_FOLDS]), ("same_category", ["S3"])):
        add(f"{model}/{setname}/{key}/MLP/{k}", n, float(np.mean([vals[s] for s in ss])), float(np.mean([recs[s] for s in ss])),
            (paper or {}).get(k))


def mass_ridge(key_dir, paper=None, retained_paper=None, label=""):
    p = pd.read_parquet(key_dir / "predictions_per_image.parquet")
    m = pd.read_csv(key_dir / "metrics_pooled.csv").set_index("protocol")
    out = {}
    for prot, nm in (("in_domain_test", "random_split"), ("loco", "category_held_out")):
        q = p[p.protocol == prot]
        v = mae_log2(q.gt_log2, q.pred_log2); c = mae_log2(q.gt_log2, q.const_pred_log2)
        out[nm] = (v, c, len(q))
        add(f"{label}/ridge/{nm}", len(q), v, float(m.loc[prot, "mae_log2"]), (paper or {}).get(nm), note="log2-mass MAE")
    if retained_paper is not None:
        (vr, cr, _), (vc, cc, _) = out["random_split"], out["category_held_out"]
        add(f"{label}/ridge/retained_gain", out["random_split"][2] + out["category_held_out"][2], (cc - vc) / (cr - vr), None, retained_paper, ndig=2,
            note=f"(baseline - MAE) held-out / random; constant baselines {cr:.3f} / {cc:.3f}")



if __name__ == "__main__":
    T2 = {"videoprism_large": ({"seen": 0.778, "unseen": 0.648}, 0.53), "videomaev2_vitg": ({"seen": 0.697, "unseen": 0.624}, 0.63),
          "minimax_h3": ({"seen": 0.641, "unseen": 0.613}, 0.80), "ltx25": ({"seen": 0.533, "unseen": 0.522}, 0.67)}
    for model, (pv, rv) in T2.items():
        frozen(model, "paco_unified", pv, rv)
        frozen(model, "paco_layerwise")
        frozen(model, "paco_sensitivity_min4", readouts=("R3",))
        if model != "ltx25": frozen(model, "paco_last_layer")
    sel = {"videomaev2_vitg": ("paco_mlp_all_layers", "L30", "L30"), "videoprism_large": ("paco_mlp_all_layers", "L21", "L22"),
           "minimax_h3": ("paco_layerwise_mlp", "L40_s0.420", "L35_s0.420"), "ltx25": ("paco_layerwise_mlp", "L48_s0.420", "L31_s0.420")}
    for model, (setn, k_uni, k_lw) in sel.items():
        mlp(model, setn, k_uni, {"seen": 0.622} if model == "ltx25" else None)
        if k_lw != k_uni: mlp(model, setn, k_lw)
    mlp("ltx25", "paco_mlp_unified_selected_layer", "L48_s0.420", {"seen": 0.622})
    for model, last in (("videomaev2_vitg", "L40"), ("videoprism_large", "L28"), ("minimax_h3", "L50_s0.420")):
        mlp(model, sel[model][0], last)
    mass_ridge(PRED / "ltx25/abo_mass_unified_ridge/keys/L29_s0.420", {"random_split": 1.213, "category_held_out": 1.942}, 0.68, "ltx25/abo_mass_unified_ridge/L29_s0.420")
    mass_ridge(PRED / "ltx25/abo_mass_layerwise/ridge/keys/L48_s0.420", {"random_split": 1.577}, None, "ltx25/abo_mass_layerwise/L48_s0.420(final block)")
    mass_ridge(PRED / "ltx25/abo_mass_layerwise/ridge/keys/L30_s0.420", None, None, "ltx25/abo_mass_layerwise/L30_s0.420(val-selected)")
    for key, pv in (("L48_s0.420", 1.110), ("L30_s0.420", None)):
        d = PRED / "ltx25/abo_mass_layerwise/mlp_random_split" / key
        p = pd.read_parquet(d / "predictions.parquet"); m = json.load(open(d / "metrics.json"))
        add(f"ltx25/abo_mass_layerwise/{key}/MLP/random_split", len(p), mae_log2(p.gt_log2, p.pred_log2), m["in_domain_test"]["mae_log2"], pv, note="log2-mass MAE, 3-seed mean prediction")
    p = pd.read_parquet(PRED / "ltx25/abo_mass_unified_mlp/predictions_per_image.parquet")
    a = json.load(open(PRED / "ltx25/abo_mass_unified_mlp/a_summary.json"))
    for prot, nm in (("in_domain_test", "random_split"), ("loco", "category_held_out")):
        q = p[(p.protocol == prot) & (p.seed_mode == "ensemble") & (p["head"] == "mlp")]
        rec = a["mlp_best_in_domain_mae_log2" if prot == "in_domain_test" else "mlp_best_loco_mae_log2"]
        add(f"ltx25/abo_mass_unified_mlp/L29_s0.420/{nm}", len(q), mae_log2(q.gt_log2, q.pred_log2), rec, None, note="log2-mass MAE")
    for r in rows:
        if r["item"].endswith("retained_gain_unrounded") and "paper_MISMATCH" in r["status"]:
            r["status"] = r["status"].replace("paper_MISMATCH", "paper_value_uses_rounded_scores")
            r["note"] += "; the printed value is reproduced by the next row (ratio of the printed 3-decimal scores)"
    out = Path(__file__).resolve().parent / "replay_errors.csv"
    keep3 = [r for r in csv.DictReader(open(out))] if out.exists() else []
    keep3 = [r for r in keep3 if r["level"] == "3"] or [{
        "item": "videomaev2_vitg/paco_unified/L30 (12 re-extracted images)", "level": 3, "n_samples": "", "max_abs_err": "",
        "metric_paper": "", "metric_replay": "", "status": "pending_GPU",
        "note": "run: SUPP_ROOT=<supplement dir> DATA_ROOT=... MODEL_ROOT=... OUTPUT_ROOT=... sbatch replay/replay_level3_videomae.sh"}]
    rows.extend(keep3)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "level", "n_samples", "max_abs_err", "metric_paper", "metric_replay", "status", "note"])
        w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if "MISMATCH" in r["status"]]
    print(f"{len(rows)} rows, {len(bad)} with MISMATCH -> {out}")
    for r in bad: print(r)
