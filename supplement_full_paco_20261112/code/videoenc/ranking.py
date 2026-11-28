"""Supplementary tables: PACO pairwise material judgement, rankings under each protocol on the same test pairs as the main leaderboard
(same 40,561 instances, same pair list), including the full-set results of the two video encoders of this run.
The main leaderboard and release directories are read only. Rows = main-leaderboard models (only rows whose pair set equals the main
leaderboard) + the 2 rows of this run; ranks by balanced accuracy, descending (1 = best), ties get the smallest rank.
Protocols:
  T1 unified evaluation: layer chosen on validation among 4 candidate layers; cosine / logistic regression / LDA on the selected layer
     (+ MLP for rows that have a selected-layer MLP);
  T2 last layer: protocol of image-encoder Table 4 (PACO rows of the image-encoder last-layer material table in release_image_encoders/final_csv)
     + the 2 rows of this run;
  T3 layer-wise: layer chosen on validation among all layers (paper_runs_20261106_layerwise/results/H_best.csv) + the 2 rows of this run;
  T4 sensitivity (at least 4 hard cells, no fallback): main-table rows + the 2 rows of this run (these 2 rows additionally drop their own
     invalid instances, so their pair set differs; they are not ranked and the footnote gives their pair counts).
usage: python ranking.py --out <dir>
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
D = Path(os.environ["OUTPUT_ROOT"])
FROZEN = ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair"
W5 = ROOT / "release_generative_models/results/v2_fair"
A = ROOT / "paper_runs_20261105/results"
NEW = {"videomaev2_g": D / "results/paco_full_videomaev2_g", "videoprism_l": D / "results/paco_full_videoprism_l"}
UU = (0, 1, 2)
NAME = {
    "dinov2_vitl14": "DINOv2 ViT-L/14", "dinov3_vits16": "DINOv3 ViT-S/16", "dinov3_vitb16": "DINOv3 ViT-B/16", "dinov3_vitl16": "DINOv3 ViT-L/16",
    "dinov3_vith16plus": "DINOv3 ViT-H+/16", "dinov3_vit7b16": "DINOv3 ViT-7B/16", "mae_vitl16": "MAE ViT-L/16",
    "siglip2_base_512": "SigLIP2 Base (fixed 512 input)", "siglip2_so400m_512": "SigLIP2 So400m (fixed 512 input)",
    "siglip2_so400m_naflex1024": "SigLIP2 So400m (variable resolution)", "qwen25vl_7b_vision": "Qwen2.5-VL-7B vision encoder",
    "dit_xl2": "DiT-XL/2", "sit_xl2": "SiT-XL/2", "sit_xl2_repa": "SiT-XL/2 + REPA", "flux_schnell": "FLUX.1-schnell", "sd15_unet": "Stable Diffusion 1.5",
    "sd21_unet": "Stable Diffusion 2.1", "sd35_medium": "Stable Diffusion 3.5 Medium", "wan21_1p3b": "Wan2.1 1.3B", "wow_1p3b": "WoW-1-Wan-1.3B",
    "cosmos25_2b": "Cosmos-Predict2.5-2B (post-trained)", "sdvae_latent": "SD VAE latent", "sd35vae_latent": "SD3.5 VAE latent",
    "vggt_1b": "VGGT-1B", "sam3": "SAM3", "sam_vith": "SAM ViT-H", "moge2_vitl": "MoGe-2 ViT-L",
    "vjepa21_vitb": "V-JEPA 2.1 ViT-B", "vjepa21_vitl": "V-JEPA 2.1 ViT-L", "vjepa21_vitg": "V-JEPA 2.1 ViT-g", "vjepa21_vitG": "V-JEPA 2.1 ViT-G",
    "qwen3vl_8b_vis": "Qwen3-VL-8B vision tower (before merger)", "ltx25_22b": "LTX-2.5 (old subset)", "minimax_h3": "MiniMax-H3 (old subset)",
    "siglip2_so400m_naflex": "SigLIP2 So400m (variable resolution, 256 low-resolution input)",
    "videomaev2_g": "VideoMAEv2 ViT-g (this run, full set)", "videoprism_l": "VideoPrism Large (this run, full set)"}
REF_PAIRS = None


def summ(d):
    s = json.loads((d / "summary.json").read_text())
    r = {"selected_key": s["selected_key"], "pair_set_differs": bool(s["pair_set_differs"]), "n_pairs": (s["n_pairs_S1"], s["n_pairs_S2uu"], s["n_pairs_S3"])}
    for ro, t in (("R0", "cosine"), ("R1", "logreg"), ("R3", "LDA")):
        if f"S1_{ro}_bacc" in s:
            r[f"seen·{t}"], r[f"unseen·{t}"], r[f"same_cat·{t}"] = s[f"S1_{ro}_bacc"], s[f"S2uu_{ro}_mean"], s[f"S3_{ro}_bacc"]
    return r


def mlp_sel(base, key):
    try:
        out = {}
        s1 = pd.read_csv(base / key / "S1/metrics.csv"); out["seen·MLP"] = float(s1[s1.group == "all"].bacc.iloc[0])
        s3 = pd.read_csv(base / key / "S3/metrics.csv"); out["same_cat·MLP"] = float(s3[s3.group == "all"].bacc.iloc[0])
        uu = []
        for k in UU:
            q = pd.read_csv(base / key / f"S2_f{k}/metrics.csv"); uu.append(float(q[(q.group == "all") & (q.test_kind == "unseen_unseen")].bacc.iloc[0]))
        out["unseen·MLP"] = float(np.mean(uu))
        return out
    except FileNotFoundError:
        return {}


def add_ranks(df, cols):
    for c in cols:
        if c in df:
            df[c + "·rank"] = df[c].rank(ascending=False, method="min").astype("Int64")
    return df


def write(df, out, name, title, notes):
    df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    lines = [title, ""] + [df.to_string(index=False, float_format=lambda x: f"{x:.3f}")] + [""] + notes
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    COLS = [f"{s}·{r}" for s in ("seen", "unseen", "same_cat") for r in ("cosine", "logreg", "LDA", "MLP")]
    rows, seen = [], set()
    srcs = [(FROZEN / "material/paco", "main leaderboard (frozen v2_fair results)"), (W5 / "material/paco", "generative-model supplement"), (A / "A_v2f/material/paco", "video encoders, single image (2026-11-05)")]
    for root, src in srcs:
        for d in sorted(root.iterdir()):
            m = d.name
            if m in seen or m in NEW or m.endswith("_rand") or m.startswith("pixel") or not (d / "summary.json").is_file():
                continue
            r = summ(d)
            if r["pair_set_differs"]:
                continue
            seen.add(m)
            r.update(mlp_sel(A / "A_material_mlp/paco" / m, r["selected_key"]))
            rows.append({"model": NAME.get(m, m), "id": m, "source": src, **r})
    for m, R in NEW.items():
        r = summ(R / "frozen/material/paco" / m); r.update(mlp_sel(R / "mlp/paco" / m, r["selected_key"]))
        rows.append({"model": NAME[m], "id": m, "source": "this run, full set (fallback rule)", **r})
    t1 = pd.DataFrame(rows)
    REF = (13893, 11658, 9686)
    bad = t1[t1["n_pairs"].map(tuple) != REF]
    t1 = t1[t1["n_pairs"].map(tuple) == REF].copy()
    pairs = {REF}
    excl = "; ".join(f"{r['model']} {tuple(r['n_pairs'])}" for _, r in bad.iterrows()) or "none"
    t1 = add_ranks(t1, COLS).sort_values("unseen·LDA", ascending=False)
    keep = ["model", "selected layer"] + [c for c in COLS if c in t1] + [c + "·rank" for c in COLS if c in t1] + ["source"]
    t1 = t1.rename(columns={"selected_key": "selected layer"})
    write(t1[[c for c in keep if c in t1]], out, "T1_unified_eval_4_candidate_layers_val_selected",
          "Supplementary Table T1  PACO pairwise material judgement · unified evaluation (layer chosen on validation among 4 candidate layers) · balanced accuracy and rank (1 = best)",
          [f"Test pairs (seen/unseen/same category) are {list(pairs)[0]} for every row, same as the main leaderboard; unseen = mean of folds 0-2; sorted by unseen·LDA.",
           "MLP is given only for rows with a selected-layer MLP result (video encoders and DINOv3 ViT-L/16); other rows are empty, and MLP ranks are computed only among rows with values.",
           f"Rows not included because their test pair counts differ from the main leaderboard: {excl}.",
           "The two rows of this run: previously 17 / 21 small objects were additionally dropped because no cell of this model's grid was more than half covered; this run uses the highest-coverage cell for these instances, so instances and pairs are identical to the main leaderboard entry by entry."])
    t4 = pd.read_csv(ROOT / "release_image_encoders/final_csv/表4_材质_最后一层.csv", encoding="utf-8-sig")
    t4 = t4[(t4["数据集"] == "PACO") & ~t4["模型"].str.contains("256 低分辨率")].copy()
    ren = {c: c.replace("已见材质", "seen").replace("未见材质", "unseen").replace("同品类配对", "same_cat").replace("余弦相似度", "cosine")
           .replace("逻辑回归", "logreg").replace("线性判别分析", "LDA").replace("神经网络", "MLP").replace("模型", "model").replace("层", "layer")
           for c in t4.columns}
    t4 = t4.rename(columns=ren).drop(columns=["数据集"])
    for c in COLS:
        t4[c] = pd.to_numeric(t4[c], errors="coerce")
    t4["source"] = "image-encoder Table 4"
    add = []
    for m, R in NEW.items():
        e = json.loads((R / "summary/extra_summary.json").read_text())["last_layer"]
        r = {"model": NAME[m], "layer": "layer %d" % int(e["selected_key"][1:]), "source": "this run, full set (fallback rule)"}
        for s, w in (("seen", "seen"), ("unseen", "unseen"), ("same_cat", "same_cat")):
            for rr, t in (("cosine", "cos"), ("logreg", "logreg"), ("LDA", "lda"), ("MLP", "mlp")):
                r[f"{s}·{rr}"] = e[f"{w}_{t}"]
        add.append(r)
    t2 = add_ranks(pd.concat([t4, pd.DataFrame(add)], ignore_index=True), COLS).sort_values("unseen·LDA", ascending=False)
    write(t2, out, "T2_last_layer", "Supplementary Table T2  PACO pairwise material judgement · last layer (image-encoder Table 4 protocol) · balanced accuracy and rank",
          ["Image-encoder rows are taken from image-encoder Table 4 in release_image_encoders/final_csv (three decimals; ranks computed on the three-decimal values); the 256 low-resolution reference row, whose pairs differ, is excluded.",
           "Test pairs are the same as the main leaderboard (seen 13893 / unseen 11658 / same category 9686)."])
    hb = pd.read_csv(ROOT / "paper_runs_20261106_layerwise/results/H_best.csv")
    hb = hb[(hb.task == "paco_material") & (hb.model != "ltx25_22b")]
    rows = []
    for m, g in hb.groupby("model", sort=False):
        r = {"model": NAME.get(m, m), "source": "layer-wise probing (2026-11-06)"}
        for ro, t in (("lda", "LDA"), ("mlp", "MLP")):
            x = g[g.readout == ro].iloc[0]
            r[f"{t}·selected layer"] = x.selected_key
            r[f"seen·{t}"], r[f"unseen·{t}"], r[f"same_cat·{t}"] = x.test_seen_S1, x.test_unseen_S2uu, x.test_S3
        rows.append(r)
    for m, R in NEW.items():
        e = json.loads((R / "summary/extra_summary.json").read_text())["layerwise"]
        r = {"model": NAME[m], "source": "this run, full set (fallback rule)", "LDA·selected layer": e["lda_selected"], "MLP·selected layer": e["mlp_selected"]}
        for s, w in (("seen", "seen"), ("unseen", "unseen"), ("same_cat", "same_cat")):
            r[f"{s}·LDA"], r[f"{s}·MLP"] = e["lda"][w], e["mlp"][w]
        rows.append(r)
    C3 = [f"{s}·{t}" for s in ("seen", "unseen", "same_cat") for t in ("LDA", "MLP")]
    t3 = add_ranks(pd.DataFrame(rows), C3).sort_values("seen·MLP", ascending=False)
    write(t3, out, "T3_layerwise_all_layers_val_selected", "Supplementary Table T3  PACO pairwise material judgement · layer-wise probing (every layer read out, layer chosen on validation) · balanced accuracy and rank",
          ["Reference rows from paper_runs_20261106_layerwise/results/H_best.csv (LTX-2.5 not included: its pair set differs); sorted by seen·MLP (the layer-wise section focuses on seen materials)."])
    rows = []
    for d in sorted((FROZEN / "valid4/material/paco").iterdir()):
        if not (d / "summary.json").is_file():
            continue
        s = json.loads((d / "summary.json").read_text())
        rows.append({"model": NAME.get(d.name, d.name), "selected layer": s["selected_key"], "seen·LDA": s["S1_R3_bacc"], "unseen·LDA": s["S2uu_R3_mean"],
                     "same_cat·LDA": s["S3_R3_bacc"], "pairs (unseen/seen/same category)": f"{s['n_pairs_S2uu']}/{s['n_pairs_S1']}/{s['n_pairs_S3']}",
                     "pair set same as main table": not s["pair_set_differs"], "source": "main-table sensitivity (at least 4 hard cells)"})
    for m, R in NEW.items():
        e = json.loads((R / "summary/extra_summary.json").read_text())["valid4"]
        rows.append({"model": NAME[m] + "†", "selected layer": e["selected_key"], "seen·LDA": e["seen_lda"], "unseen·LDA": e["unseen_lda"],
                     "same_cat·LDA": e["same_cat_lda"], "pairs (unseen/seen/same category)": f"{e['n_pairs_unseen']}/{e['n_pairs_seen']}/{e['n_pairs_same_cat']}",
                     "pair set same as main table": not e["pair_set_differs"], "source": "this run (rule without fallback)"})
    t5 = pd.DataFrame(rows)
    same = t5["pair set same as main table"]
    for c in ("seen·LDA", "unseen·LDA", "same_cat·LDA"):
        t5[c + "·rank"] = pd.Series(pd.NA, index=t5.index, dtype="Int64")
        t5.loc[same, c + "·rank"] = t5.loc[same, c].rank(ascending=False, method="min").astype("Int64")
    t5 = t5.sort_values("unseen·LDA", ascending=False)
    n4 = {m: json.loads((R / "summary/extra_summary.json").read_text())["valid4"] for m, R in NEW.items()}
    write(t5, out, "T4_sensitivity_min4_hard_cells", "Supplementary Table T4  PACO pairwise material judgement · sensitivity: at least 4 cells of each object more than half covered (LDA only)",
          ["† The two rows of this run keep the rule unchanged, without fallback: on top of the main-table sensitivity drop set (%d instances), this model's own invalid instances are additionally dropped (VideoMAEv2 %s, VideoPrism %s); "
           "their test pair counts are given in a column, differ from the main table, and are not ranked." % (n4["videomaev2_g"]["n_drop_union"], n4["videomaev2_g"]["n_extra_dropped_own_invalid"],
                                              n4["videoprism_l"]["n_extra_dropped_own_invalid"]),
           "Main-table rows whose pair set differs from the main table (variable resolution with 256 input, LTX-2.5, MiniMax-H3) are not ranked either."])
    print("wrote", out)


if __name__ == "__main__":
    main()
