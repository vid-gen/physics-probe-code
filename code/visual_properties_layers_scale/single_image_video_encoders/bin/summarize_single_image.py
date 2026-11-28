"""Collect single-image results into T/results/<item>/ (csv + summary.txt). Robust to missing pieces (marked '-').
usage: python summarize_A.py
"""
from __future__ import annotations
import os

import csv
import json
import math
import time
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
RV = T / "results/single_image_v2f"
RM = T / "results/single_image_mass_mlp"
RMM = T / "results/single_image_material_mlp"
RS = T / "results/single_image_shuffle_mass"
FROZEN = ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair"
W5 = Path(os.environ.get("OUTPUT_ROOT", "")) / "generative_sf/work/results/v2_fair"
UU = {"abo": (0, 1, 2, 3), "paco": (0, 1, 2)}

NAMES = {
    "vjepa21_vitl": "V-JEPA 2.1 ViT-L", "videomaev2_g": "VideoMAEv2 ViT-g", "videoprism_l": "VideoPrism-L",
    "qwen3vl_8b_vis": "Qwen3-VL-8B vision tower", "vjepa21_vitb": "V-JEPA 2.1 ViT-B", "vjepa21_vitg": "V-JEPA 2.1 ViT-g",
    "vjepa21_vitG": "V-JEPA 2.1 ViT-G", "dinov3_vitl16": "DINOv3 ViT-L/16", "ltx25_22b": "LTX-2.5",
    "vggt_1b": "VGGT-1B", "cosmos25_2b": "Cosmos-Predict2.5-2B (post-trained)",
    "dinov3_vitl16_rand": "DINOv3 ViT-L/16 random init", "vjepa21_vitl_rand": "V-JEPA 2.1 ViT-L random init",
    "vggt_1b_rand": "VGGT-1B random init", "pixel_patch16": "pixels: 16x16 patches (object-pooled)",
    "pixel_img32": "pixels: 32x32 global", "pixel_img32_pca256": "pixels: 32x32 global, PCA-256",
}


def rj(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def rcsv(p):
    try:
        with open(p) as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def f3(x):
    try:
        x = float(x)
        return "-" if math.isnan(x) else f"{x:.3f}"
    except Exception:
        return "-"


def mass_ridge(root, m):
    d = root / "mass136" / m
    sel = rj(d / "selected.json")
    if not sel or not (d / "DONE").is_file():
        return {}
    k = sel["selected_key"]
    pm = {r["protocol"]: r for r in rcsv(d / "keys" / k / "metrics_pooled.csv")}
    out = {"mass_key": k, "ridge_random": pm.get("in_domain_test", {}).get("mae_log2"),
           "ridge_catout": pm.get("loco", {}).get("mae_log2")}
    per = []
    for r in rcsv(d / "candidates.csv"):
        per.append({"key": r["key"], "val": r["val_mae_log2"], "random": r["report_in_domain_test_mae_log2"],
                    "catout": r["report_loco_mae_log2"], "selected": r["key"] == k})
    out["per_layer"] = per
    return out


def mass_mlp(m, key):
    s = rj(RM / f"{m}__{key}" / "a_summary.json")
    if not s:
        return {}
    return {"mlp_random": s["mlp_best_in_domain_mae_log2"], "mlp_catout": s["mlp_best_loco_mae_log2"],
            "linadamw_random": s["linear_best_in_domain_mae_log2"], "linadamw_catout": s["linear_best_loco_mae_log2"]}


def material(root, ds, m):
    d = root / "material" / ds / m
    s = rj(d / "summary.json")
    sel = rj(d / "selected.json")
    if not s or not (d / "DONE").is_file():
        return {}
    out = {"key": sel["selected_key"], "pair_set_differs": s.get("pair_set_differs"),
           "seen_cos": s.get("S1_R0_bacc"), "seen_logreg": s.get("S1_R1_bacc"), "seen_lda": s.get("S1_R3_bacc"),
           "out_cos": s.get("S2uu_R0_mean"), "out_logreg": s.get("S2uu_R1_mean"), "out_lda": s.get("S2uu_R3_mean"),
           "n_seen": s.get("n_pairs_S1"), "n_out": s.get("n_pairs_S2uu")}
    per = {}
    for r in rcsv(d / "metrics_R3_allkeys.csv"):
        if r["group"] != "all":
            continue
        e = per.setdefault(r["key"], {"seen": None, "uu": []})
        if r["split_name"] == "S1":
            e["seen"] = r["bacc"]
        elif r["split_name"].startswith("S2") and r["test_kind"] == "unseen_unseen" and int(r["fold"]) in UU[ds]:
            e["uu"].append(float(r["bacc"]))
    out["per_layer_lda"] = {k: (v["seen"], (sum(v["uu"]) / len(v["uu"])) if len(v["uu"]) == len(UU[ds]) else None)
                            for k, v in per.items()}
    return out


def mat_mlp(ds, m, key):
    base = RMM / ds / m / key
    s1 = [r for r in rcsv(base / "S1" / "metrics.csv") if r["group"] == "all"]
    uu = []
    for k in UU[ds]:
        rr = [r for r in rcsv(base / f"S2_f{k}" / "metrics.csv") if r["group"] == "all" and r["test_kind"] == "unseen_unseen"]
        if rr:
            uu.append(float(rr[0]["bacc"]))
    return {"seen_mlp": s1[0]["bacc"] if s1 else None, "out_mlp": (sum(uu) / len(uu)) if len(uu) == len(UU[ds]) else None}


def write_csv(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def row_for(m, root):
    r = {"model": m, "name": NAMES.get(m, m)}
    mr = mass_ridge(root, m)
    r.update({k: v for k, v in mr.items() if k != "per_layer"})
    if mr.get("mass_key"):
        r.update(mass_mlp(m, mr["mass_key"]))
    for ds in ("abo", "paco"):
        mt = material(root, ds, m)
        for k, v in mt.items():
            if k != "per_layer_lda":
                r[f"{ds}_{k}"] = v
        if mt.get("key"):
            for k, v in mat_mlp(ds, m, mt["key"]).items():
                r[f"{ds}_{k}"] = v
    return r, mr.get("per_layer", []), {ds: material(root, ds, m).get("per_layer_lda", {}) for ds in ("abo", "paco")}


def table_txt(rows, title):
    hdr = (f"{'model':38s} {'mkey':>10s} {'rand':>6s} {'catout':>6s} {'MLPr':>6s} {'MLPc':>6s} | "
           f"{'PACO seen cos/lr/lda/mlp':>27s} | {'PACO out cos/lr/lda/mlp':>27s} | {'ABO seen lda/mlp':>16s} {'ABO out lda/mlp':>16s}")
    lines = [title, hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r['name'][:38]:38s} {str(r.get('mass_key', '-')):>10s} {f3(r.get('ridge_random')):>6s} {f3(r.get('ridge_catout')):>6s} "
            f"{f3(r.get('mlp_random')):>6s} {f3(r.get('mlp_catout')):>6s} | "
            + "/".join(f3(r.get(f"paco_seen_{x}")) for x in ("cos", "logreg", "lda", "mlp")).rjust(27) + " | "
            + "/".join(f3(r.get(f"paco_out_{x}")) for x in ("cos", "logreg", "lda", "mlp")).rjust(27) + " | "
            + "/".join(f3(r.get(f"abo_seen_{x}")) for x in ("lda", "mlp")).rjust(16) + " "
            + "/".join(f3(r.get(f"abo_out_{x}")) for x in ("lda", "mlp")).rjust(16))
    return "\n".join(lines)


def main():
    stamp = time.strftime("%F %T")
    p01 = ["vjepa21_vitl", "videomaev2_g", "videoprism_l", "qwen3vl_8b_vis", "vjepa21_vitb", "vjepa21_vitg", "vjepa21_vitG",
           "dinov3_vitl16"]
    rows, perm, permat = [], [], []
    for m in p01:
        r, pl, plm = row_for(m, RV)
        rows.append(r)
        for x in pl:
            perm.append({"model": m, **x})
        for ds, d in plm.items():
            for k, (seen, uu) in d.items():
                mm = mat_mlp(ds, m, k)
                permat.append({"model": m, "dataset": ds, "key": k, "lda_seen": seen, "lda_out": uu,
                               "mlp_seen": mm["seen_mlp"], "mlp_out": mm["out_mlp"]})
    out = T / "results/video_encoders_single_image"
    write_csv(out / "table1_video_rows.csv", rows)
    write_csv(out / "per_layer_mass_ridge.csv", perm)
    write_csv(out / "per_layer_material.csv", permat)
    txt = [f"video_encoders_single_image video encoders on single-image ABO mass136 / ABO & PACO material (v2_fair protocol), generated {stamp}",
           "mass: log2-mass MAE (lower better), ridge on val-selected key; MLP = v1 MLP-head protocol on the same key;",
           "material: balanced accuracy, seen = S1, out = S2 unseen-unseen mean over folds; cos=R0, lr=R1, lda=R3 (frozen v2), mlp=R4.",
           "DINOv3-L row = re-extracted reference (must equal the frozen Table-1 row 0.716/1.266/0.834/0.691).", "",
           table_txt(rows, "Table 1 video rows (+ scale B/g/G, + DINOv3-L reference)"), "",
           "per-layer: per_layer_mass_ridge.csv, per_layer_material.csv; CIs: T/results/bootstrap_ci/table1_ci.csv"]
    (out / "summary.txt").write_text("\n".join(txt) + "\n")
    rows4 = []
    for m in ("dinov3_vitl16", "vggt_1b", "ltx25_22b", "cosmos25_2b"):
        r, _, _ = row_for(m, RV)
        rows4.append({k: r.get(k) for k in ("model", "name", "mass_key", "ridge_random", "ridge_catout", "mlp_random",
                                             "mlp_catout", "linadamw_random", "linadamw_catout")})
    mat4 = []
    for m, root in (("dinov3_vitl16", FROZEN), ("vggt_1b", FROZEN), ("ltx25_22b", FROZEN), ("cosmos25_2b", W5)):
        for ds in ("abo", "paco"):
            mt = material(root, ds, m)
            if mt.get("key"):
                mm = mat_mlp(ds, m, mt["key"])
                mat4.append({"model": m, "dataset": ds, "key": mt["key"], "pair_set_differs": mt.get("pair_set_differs"),
                             **{f"seen_{x}": mt.get(f"seen_{x}") for x in ("cos", "logreg", "lda")}, "seen_mlp": mm["seen_mlp"],
                             **{f"out_{x}": mt.get(f"out_{x}") for x in ("cos", "logreg", "lda")}, "out_mlp": mm["out_mlp"]})
    out = T / "results/mlp_vs_ridge_mass"
    write_csv(out / "material_4readouts.csv", mat4)
    write_csv(out / "abo_mass_mlp_vs_ridge.csv", rows4)
    lines = [f"mlp_vs_ridge_mass ABO mass136: ridge vs MLP head on the ridge-selected key (MAE_log2, lower better), generated {stamp}",
             "reference anchors: LTX ridge 1.213/1.942 (GEN T2); DINOv3-L MLP v1 0.568/1.205; VGGT ridge 0.834/1.672; Cosmos ridge 1.229/2.114",
             f"{'model':38s} {'key':>11s} {'ridge rand':>10s} {'ridge cat':>10s} {'MLP rand':>9s} {'MLP cat':>9s} {'linAdamW r':>10s} {'linAdamW c':>10s}"]
    for r in rows4:
        lines.append(f"{r['name'][:38]:38s} {str(r.get('mass_key')):>11s} {f3(r['ridge_random']):>10s} {f3(r['ridge_catout']):>10s} "
                     f"{f3(r['mlp_random']):>9s} {f3(r['mlp_catout']):>9s} {f3(r['linadamw_random']):>10s} {f3(r['linadamw_catout']):>10s}")
    lines.append("material (bacc; cos/logreg/LDA from frozen v2_fair / generative-model supplement results, MLP = R4 rerun on the frozen selected key):")
    for r in mat4:
        lines.append(f"  {r['model']:16s} {r['dataset']:4s} {r['key']:>11s} seen " + "/".join(f3(r[f'seen_{x}']) for x in ("cos","logreg","lda","mlp"))
                     + "  out " + "/".join(f3(r[f'out_{x}']) for x in ("cos","logreg","lda","mlp")) + ("  (own pair subset)" if r["pair_set_differs"] else ""))
    lines.append("Genesis MLP per label (LTX, Cosmos post-trained): already in first_round/results/genesis_probe/v_next/"
                 "genesis_extended_results.csv (readout=mlp128, 783 rows each) -> no rerun needed.")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    for item, models, refs in (("random_init_controls", ["dinov3_vitl16_rand", "vjepa21_vitl_rand", "vggt_1b_rand"],
                                ["dinov3_vitl16", "vjepa21_vitl", "vggt_1b"]),
                               ("pixel_baselines", ["pixel_patch16", "pixel_img32", "pixel_img32_pca256"], [])):
        rr = []
        for m in models + refs:
            root = RV
            if m == "vggt_1b" and not (RV / "material/paco/vggt_1b/DONE").is_file():
                root = FROZEN
            r, _, _ = row_for(m, root)
            rr.append(r)
        out = T / f"results/{item}"
        write_csv(out / "rows.csv", rr)
        (out / "summary.txt").write_text(
            f"{item} generated {stamp} (same protocol as Table 1; trained reference rows below the controls)\n"
            + table_txt(rr, item) + "\n")
    rr = []
    for sd in sorted(RS.glob("seed*")):
        for d in sorted((sd / "mass136").glob("*")):
            sel = rj(d / "selected.json")
            if not sel or not (d / "DONE").is_file():
                continue
            pm = {r["protocol"]: r for r in rcsv(d / "keys" / sel["selected_key"] / "metrics_pooled.csv")}
            rr.append({"seed": sd.name, "model": d.name, "key": sel["selected_key"],
                       "random": pm.get("in_domain_test", {}).get("mae_log2"),
                       "random_const": pm.get("in_domain_test", {}).get("const_mae_log2"),
                       "catout": pm.get("loco", {}).get("mae_log2"), "catout_const": pm.get("loco", {}).get("const_mae_log2")})
    out = T / "results/shuffled_label_control"
    write_csv(out / "shuffled_label_mass.csv", rr)
    agg = {}
    for r in rr:
        agg.setdefault(r["model"], []).append(r)
    lines = [f"shuffled_label_control ABO mass136 control task: labels permuted across images (5 seeds), frozen ridge pipeline; generated {stamp}",
             f"{'model':24s} {'n':>2s} {'rand MAE':>9s} {'const':>7s} {'cat MAE':>8s} {'const':>7s}   real ridge rand/cat"]
    for m, v in sorted(agg.items()):
        def mean(k):
            xs = [float(x[k]) for x in v if x.get(k) not in (None, "")]
            return sum(xs) / len(xs) if xs else float("nan")
        real = mass_ridge(RV, m)
        lines.append(f"{m:24s} {len(v):2d} {mean('random'):9.3f} {mean('random_const'):7.3f} {mean('catout'):8.3f} "
                     f"{mean('catout_const'):7.3f}   {f3(real.get('ridge_random'))}/{f3(real.get('ridge_catout'))}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("summaries written", stamp)


if __name__ == "__main__":
    main()
