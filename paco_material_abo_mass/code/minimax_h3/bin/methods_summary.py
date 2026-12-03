"""MiniMax-H3 PACO material: summary of all readouts + supplementary tables (main board / release directories untouched;
the supplementary tables are written separately under results/).
Output RUN/results/minimax_h3_paco/supplement/:
  T1_unified_ranking.{csv,txt}   models evaluated on the shared test pairs, including MiniMax-H3 with fallback pooling.
                                 Reports the validation-selected layer, rank and 95% interval.
  T2_valid4.{csv,txt}            ">= 4 hard patches" sensitivity table: H3 under the original rule (no fallback), with the actual
                                 numbers of qualifying instances and pairs + footnote
  T3_last_layer.{csv,txt}        last layer (layer 50 @ selected noise level) cosine / logistic regression / LDA / neural network,
                                 plus the existing DINOv3/MAE last-layer MLP numbers
  T4_layers_lda.{csv,txt}        layers 10/20/30/40/50 (selected level), LDA seen / unseen / same-category (matches Table 5)
  T5_layerwise.{csv,txt}         layerwise (50 layers) LDA and MLP val/test, validation-selected layer; plus existing layerwise
                                 bests of DINOv3-L etc.
  layerwise.json, checks.json (anchor: layerwise LDA bit-identical to the unified evaluation on the old 5 layers; all 300 MLP units present)
usage: python methods_summary.py   (exit 1 = some check failed)"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
RUN = Path(os.environ["OUTPUT_ROOT"])
R = RUN / "results/minimax_h3_paco"
E = R / "full_fallback"
OUT = R / "supplement"
C = Path(os.environ["PROBE_REPO"])
UU = (0, 1, 2)
SPL = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")
NICE = {
    "dinov3_vits16": "DINOv3 ViT-S/16",
    "dinov3_vitb16": "DINOv3 ViT-B/16",
    "dinov3_vitl16": "DINOv3 ViT-L/16",
    "dinov3_vith16plus": "DINOv3 ViT-H+/16",
    "dinov3_vit7b16": "DINOv3 ViT-7B/16",
    "mae_vitl16": "MAE ViT-L/16",
    "minimax_h3": "MiniMax-H3 (full set, fallback rule)",
    "flux_schnell": "FLUX.1-schnell",
    "siglip2_base_512": "SigLIP2 Base (fixed 512 input)",
    "moge2_vitl": "MoGe-2 ViT-L",
    "sam3": "SAM 3",
    "vggt_1b": "VGGT-1B",
    "ltx25_22b": "LTX-2.5",
    "wow_1p3b": "WoW-1-Wan-1.3B",
    "cosmos25_2b": "Cosmos-Predict2.5-2B",
    "vjepa2_vitl_256": "V-JEPA 2 ViT-L",
    "vjepa2_vitg_256": "V-JEPA 2 ViT-g (256)",
    "vjepa21_vitb": "V-JEPA 2.1 ViT-B",
    "vjepa21_vitl": "V-JEPA 2.1 ViT-L",
    "vjepa21_vitg": "V-JEPA 2.1 ViT-g",
    "vjepa21_vitG": "V-JEPA 2.1 ViT-G",
    "videomaev2_g": "VideoMAEv2 ViT-g",
    "videoprism_l": "VideoPrism Large",
    "qwen3vl_8b_vis": "Qwen3-VL-8B (visual)",
    "video_depth_anything_vitb": "Video Depth Anything-B",
    "vda_b": "Video Depth Anything-B",
}
checks, fails = {}, []
RO = {"lda": "LDA", "mlp": "MLP", "ridge": "ridge"}


def f3(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{float(x):.3f}"


def layer_of(k):
    return int(re.match(r"L(\d+)", k).group(1))


def table3_row(s):
    return [s.get("S2uu_R0_mean"), s.get("S2uu_R1_mean"), s.get("S2uu_R3_mean"), s.get("S1_R0_bacc"), s.get("S1_R1_bacc"),
            s.get("S1_R3_bacc"), s.get("S3_R0_bacc"), s.get("S3_R1_bacc"), s.get("S3_R3_bacc")]


def write(name, df, lines):
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def lda_from_allkeys(a, k):
    g = a[(a["key"] == k) & (a["group"] == "all")]
    s1 = g[g.split_name == "S1"]["bacc"]
    uu = g[g.split_name.str.startswith("S2") & (g.test_kind == "unseen_unseen") & g.fold.isin(UU)]["bacc"]
    s3 = g[g.split_name == "S3"]["bacc"]
    return {"seen": float(s1.iloc[0]), "unseen": float(uu.mean()) if len(uu) == 3 else None, "samecat": float(s3.iloc[0])}


def mlp_unit_summary(kd):
    if not all((kd / s / "DONE").is_file() for s in SPL):
        return None
    val, tst = {}, {}
    for s in SPL:
        mt = pd.read_csv(kd / s / "metrics.csv")
        mt = mt[mt["group"] == "all"]
        val[s] = float(mt["val_bacc"].iloc[0])
        if s == "S1":
            tst["seen"] = float(mt["bacc"].iloc[0])
        elif s == "S3":
            tst["samecat"] = float(mt["bacc"].iloc[0])
        elif int(s[-1]) in UU:
            tst.setdefault("_uu", []).append(float(mt[mt["test_kind"] == "unseen_unseen"]["bacc"].iloc[0]))
    return {"val_S2_mean": float(np.mean([val[f"S2_f{i}"] for i in range(4)])), "val_S1": val["S1"],
            "seen": tst["seen"], "unseen": float(np.mean(tst["_uu"])), "samecat": tst["samecat"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full = E / "results/material/paco/minimax_h3"
    sf = json.loads((full / "summary.json").read_text())
    sel = sf["selected_key"]
    sig = sel.split("_", 1)[1]
    lb = pd.read_csv(E / "summary_main/leaderboard_paco.csv")
    lb = lb[lb.model.isin(NICE)].copy()
    # Paired intervals in this input compare adjacent rows of the original table.
    lb["tie_with_prev"] &= lb["rank"].diff().eq(1)
    lb.loc[lb.ranked, "rank"] = range(1, int(lb.ranked.sum()) + 1)
    rows, lines = [], []
    for _, r in lb.iterrows():
        m = r["model"]
        d = (full if m == "minimax_h3" else C / "results/v2_fair/material/paco" / m)
        s = json.loads((d / "summary.json").read_text())
        rows.append({"rank": int(r["rank"]) if r["ranked"] else None, "model": m, "name": NICE.get(m, m), "selected_key": r["selected_key"],
                     **dict(zip(["unseen_cos", "unseen_logit", "unseen_lda", "seen_cos", "seen_logit", "seen_lda",
                                 "samecat_cos", "samecat_logit", "samecat_lda"], table3_row(s))),
                     "unseen_lda_ci95_low": r["S2uu_R3_ci95_low"], "unseen_lda_ci95_high": r["S2uu_R3_ci95_high"],
                     "tie_with_prev": bool(r["tie_with_prev"]), "n_pairs": f"{s['n_pairs_S1']}/{s['n_pairs_S2uu']}/{s['n_pairs_S3']}"})
    t1 = pd.DataFrame(rows)
    t1["pair_set_differs"] = [bool(x) for x in lb["pair_set_differs"]]
    npairs = set(t1.loc[~t1.pair_set_differs, "n_pairs"])
    checks["T1_reference_rows_pair_set_differs"] = t1.loc[t1.pair_set_differs, "model"].tolist()
    checks["T1_same_pairs_all_rows"] = npairs == {"13893/11658/9686"} and not bool(t1.loc[t1.model == "minimax_h3", "pair_set_differs"].iloc[0])
    if not checks["T1_same_pairs_all_rows"]:
        fails.append(f"T1 pair counts of rows on the shared pair set are inconsistent {npairs}")
    lines += ["Supplementary Table T1  PACO material pair judgement · unified evaluation (same readout and test pairs as main-board Table 3; ranking after adding MiniMax-H3 full set with fallback)",
              "The main board and release directories are unchanged; this table only gives the ranking including MiniMax-H3 as a supplement.",
              "Metric: balanced accuracy (mean of the per-class accuracies, 0.5 = chance). Unseen material = both test materials unseen in training (mean of 3 folds, main metric, rows sorted by its LDA);",
              "seen material = random split by image; same-category pairs = both objects belong to the same object category. Test pairs seen 13893 / unseen 11658 / same-category 9686, identical for all rows.",
              "MiniMax-H3: 16x16 grid (32 pixels per patch); the 9287 instances without any patch covered >= 50% use the patch(es) with the highest coverage instead (ties averaged).",
              "-" * 150,
              f"{'rank':<4}{'model':<44}{'selected':<14}{'unseen: cos logit lda':<24}{'seen: cos logit lda':<24}{'samecat: cos logit lda':<24}{'unseen lda 95% CI':<18}"]
    for r in rows:
        lines.append(f"{(str(r['rank']) if r['rank'] else '-'):<4}{r['name']:<44}{r['selected_key']:<14}"
                     f"{f3(r['unseen_cos'])} {f3(r['unseen_logit'])} {f3(r['unseen_lda'])}       "
                     f"{f3(r['seen_cos'])} {f3(r['seen_logit'])} {f3(r['seen_lda'])}       "
                     f"{f3(r['samecat_cos'])} {f3(r['samecat_logit'])} {f3(r['samecat_lda'])}       "
                     f"[{f3(r['unseen_lda_ci95_low'])}, {f3(r['unseen_lda_ci95_high'])}]" + ("  tied with previous" if r["tie_with_prev"] else "")
                     + (f"  (reference row: coarser input, different pair set {r['n_pairs']}, unranked, as in main-board Table 3)" if r["model"] != "minimax_h3" and r["rank"] is None else ""))
    write("T1_unified_ranking", t1, lines)
    v4 = R / "old_subset_repro/results/valid4/material/paco/minimax_h3/summary.json"
    s4 = json.loads(v4.read_text())
    cov = pd.read_parquet(RUN / "h3/cover/paco_h3_cover_info.parquet")
    cov["sid"] = cov.image_id.astype(str) + "_" + cov.ann_id.astype(str)
    kept4 = set((RUN / "h3/ref_lists/paco_valid4/instances_kept.txt").read_text().split())
    c4 = cov[cov.sid.isin(kept4)]
    n_ok = int((c4.n_hard >= 4).sum())
    n0, n13 = int((c4.n_hard == 0).sum()), int(((c4.n_hard >= 1) & (c4.n_hard < 4)).sum())
    lb4 = pd.read_csv(R / "old_subset_repro/summary_valid4/leaderboard_paco.csv")
    lb4 = lb4[lb4.model.isin(NICE)].copy()
    ranked = lb4["rank"].gt(0)
    lb4.loc[ranked, "rank"] = range(1, int(ranked.sum()) + 1)
    t2 = lb4[["model", "rank", "selected_key", "S2uu_R3_mean", "S1_R3_bacc", "S3_R3_bacc", "S2uu_R3_ci95_low", "S2uu_R3_ci95_high",
              "n_pairs_S1", "n_pairs_S2uu", "n_pairs_S3", "pair_set_differs"]].copy()
    t2["name"] = [NICE.get(m, m).replace(" (full set, fallback rule)", " (original rule, no fallback)") for m in t2.model]
    lines = ["Supplementary Table T2  PACO material · sensitivity table (every object needs at least 4 patches covered more than half; LDA only)",
             f"MiniMax-H3 under the original rule, no fallback: of the reference list (shared by the other models, {len(kept4)} instances) only {n_ok} meet the condition on the H3 grid,",
             f"test pairs seen {s4['n_pairs_S1']} / unseen {s4['n_pairs_S2uu']} / same-category {s4['n_pairs_S3']} (other rows 9692/8012/6738).",
             f"Footnote: H3 has 32 pixels per patch (16x16 grid), coarser than the other models (14-16 pixels per patch); {len(kept4) - n_ok} instances of the same list fail the condition"
             f" ({n0} have no patch covered more than half, {n13} have only 1-3), so the H3 row has a different pair set and is not ranked.",
             "-" * 120, f"{'rank':<4}{'model':<44}{'selected':<14}{'unseen lda':<10}{'seen lda':<10}{'samecat lda':<12}{'pairs':<20}"]
    for _, r in t2.iterrows():
        lines.append(f"{(str(int(r['rank'])) if r['rank'] else '-'):<4}{r['name']:<44}{r['selected_key']:<14}{f3(r.S2uu_R3_mean):<10}"
                     f"{f3(r.S1_R3_bacc):<10}{f3(r.S3_R3_bacc):<12}{int(r.n_pairs_S1)}/{int(r.n_pairs_S2uu)}/{int(r.n_pairs_S3)}")
    checks["T2_counts"] = {"n_ref": len(kept4), "n_meet": n_ok, "n_zero": n0, "n_1to3": n13}
    write("T2_valid4", t2, lines)
    lwd = E / "layerwise/frozen/material/paco/minimax_h3"
    a_lw = pd.read_csv(lwd / "metrics_R3_allkeys.csv")
    cand = pd.read_csv(lwd / "candidates.csv").set_index("key")
    a_full = pd.read_csv(full / "metrics_R3_allkeys.csv")
    anc = {}
    for l in (10, 20, 30, 40, 50):
        k = f"L{l}_{sig}"
        x = a_lw[(a_lw.key == k)].sort_values(["split_name", "test_kind", "group", "fold"]).reset_index(drop=True)
        y = a_full[(a_full.key == k)].sort_values(["split_name", "test_kind", "group", "fold"]).reset_index(drop=True)
        anc[k] = float(np.nanmax(np.abs(x["bacc"].to_numpy() - y["bacc"].to_numpy()))) if len(x) == len(y) and len(x) else None
    checks["layerwise_lda_anchor_maxdiff"] = anc
    if not all(v == 0.0 for v in anc.values()):
        fails.append(f"layerwise LDA differs from the unified evaluation on the old 5 layers {anc}")
    layers = {}
    keys = [f"L{i}_{sig}" for i in range(1, 51)]
    nmlp = 0
    for k in keys:
        e = {"lda": {**lda_from_allkeys(a_lw, k), "val_S2_mean": float(cand.loc[k, "val_bacc_R3_S2_mean"]),
                     "val_S1": float(cand.loc[k, "val_bacc_R3_S1"])}}
        m = mlp_unit_summary(E / "layerwise/minimax_h3/mlp" / k)
        if m:
            e["mlp"] = m
            nmlp += 1
        layers[k] = e
    checks["mlp_layers_complete"] = nmlp
    if nmlp != 50:
        fails.append(f"MLP complete for only {nmlp}/50 layers")
    lda_sel = json.loads((lwd / "selected.json").read_text())["selected_key"]
    mk = sorted([(k, e["mlp"]) for k, e in layers.items() if "mlp" in e], key=lambda t: (-t[1]["val_S2_mean"], -t[1]["val_S1"], layer_of(t[0])))
    mlp_sel = mk[0][0] if mk else None
    mlp_sel_s1 = sorted(mk, key=lambda t: (-t[1]["val_S1"], layer_of(t[0])))[0][0] if mk else None
    lwj = {"model": "minimax_h3", "task": "paco_material", "sigma": sig, "unified_selected_key": sel, "lda_selected": lda_sel,
           "mlp_selected": mlp_sel, "mlp_selected_by_S1_val": mlp_sel_s1, "layers": layers}
    (E / "layerwise/layerwise.json").write_text(json.dumps(lwj, indent=1, default=float))
    rows = []
    for k, e in layers.items():
        for ro, d in e.items():
            rows.append({"key": k, "layer": layer_of(k), "readout": {"lda": "LDA", "mlp": "MLP"}[ro], **d})
    t5 = pd.DataFrame(rows)
    hb = pd.read_csv(ROOT / "paper_runs_20261106_layerwise/results/H_best.csv")
    hb = hb[(hb.task == "paco_material") & hb.model.isin(NICE)]
    lines = [f"Supplementary Table T5  MiniMax-H3 PACO material · layerwise probe (all 50 layers @ noise {sig[1:]}, the level selected on validation by the unified evaluation; same method as the 2026-11-06 layerwise probe)",
             "Layer and hyperparameters are both selected on validation: LDA selects the layer by the S2 validation mean (built into the frozen readout), the neural network by the S2 validation mean, then by S1 validation.",
             f"LDA selected {lda_sel}; neural network selected {mlp_sel} (by seen validation: {mlp_sel_s1}). Full per-layer numbers in T5_layerwise.csv, layerwise.json.",
             "-" * 110, f"{'model':<34}{'readout':<10}{'selected':<14}{'seen':<8}{'unseen':<8}{'samecat':<8}"]
    for ro, k in (("lda", lda_sel), ("mlp", mlp_sel)):
        if k and ro in layers[k]:
            d = layers[k][ro]
            lines.append(f"{'MiniMax-H3 (full set, fallback rule)':<34}{RO[ro]:<10}{k:<14}{f3(d['seen']):<8}{f3(d['unseen']):<8}{f3(d['samecat']):<8}")
    lines.append("Existing layerwise results (paper_runs_20261106_layerwise/results/H_best.csv; LTX-2.5 on its own pair subset):")
    for _, r in hb.iterrows():
        lines.append(f"{NICE.get(r.model, r.model):<34}{RO.get(r.readout, r.readout):<10}{str(r.selected_key):<14}"
                     f"{f3(r.test_seen_S1):<8}{f3(r.test_unseen_S2uu):<8}{f3(r.test_S3):<8}")
    write("T5_layerwise", t5, lines)
    rows, lines = [], [f"Supplementary Table T4  MiniMax-H3 PACO material · LDA at 5 layers (noise {sig[1:]}; cell = seen / unseen / same-category; matches Table 5 of the image-encoder tables)"]
    for l in (10, 20, 30, 40, 50):
        d = lda_from_allkeys(a_full, f"L{l}_{sig}")
        rows.append({"layer": l, **d})
        lines.append(f"  layer {l} ({l * 2}% depth)  {f3(d['seen'])} / {f3(d['unseen'])} / {f3(d['samecat'])}")
    write("T4_layers_lda", pd.DataFrame(rows), lines)
    sl = json.loads((E / "last_layer/frozen/material/paco/minimax_h3/summary.json").read_text())
    ml = layers.get(f"L50_{sig}", {}).get("mlp")
    msel = layers.get(sel, {}).get("mlp")
    ref = pd.read_csv(ROOT / "release_image_encoders/material_mlp/summary/material_lastlayer_mlp.csv")
    ref = ref[(ref["数据集"] == "PACO") & ref["模型"].isin(["dinov3_vitl16", "mae_vitl16", "dinov3_vit7b16"])]
    t3 = {"last_key": f"L50_{sig}", "seen": [sl["S1_R0_bacc"], sl["S1_R1_bacc"], sl["S1_R3_bacc"], ml and ml["seen"]],
          "unseen": [sl["S2uu_R0_mean"], sl["S2uu_R1_mean"], sl["S2uu_R3_mean"], ml and ml["unseen"]],
          "samecat": [sl["S3_R0_bacc"], sl["S3_R1_bacc"], sl["S3_R3_bacc"], ml and ml["samecat"]],
          "mlp_at_unified_selected_key": {"key": sel, **(msel or {})}}
    lines = [f"Supplementary Table T3  MiniMax-H3 PACO material · last layer (layer 50 @ noise {sig[1:]}), four readouts (matches Table 4 of the image-encoder tables; columns = cosine / logistic regression / LDA / neural network)",
             f"  seen material      {' / '.join(f3(x) for x in t3['seen'])}",
             f"  unseen material    {' / '.join(f3(x) for x in t3['unseen'])}",
             f"  same-category pairs {' / '.join(f3(x) for x in t3['samecat'])}",
             f"Neural-network readout at the unified-evaluation selected layer {sel} (matches Table 10 of the generative-model tables): seen {f3((msel or {}).get('seen'))} / unseen {f3((msel or {}).get('unseen'))} / same-category {f3((msel or {}).get('samecat'))}",
             "Existing last-layer neural-network readouts (release_image_encoders/material_mlp/summary/material_lastlayer_mlp.csv):"]
    for m, g in ref.groupby("模型"):
        v = dict(zip(g["划分"], g["平衡准确率"]))
        lines.append(f"  {NICE.get(m, m):<24}{g['层'].iloc[0]:<6} seen {f3(v.get('已见材质'))} / unseen {f3(v.get('未见材质'))} / same-category {f3(v.get('同品类配对'))}")
    (OUT / "T3_last_layer.json").write_text(json.dumps(t3, indent=1, default=float, ensure_ascii=False))
    write("T3_last_layer", pd.DataFrame([{"set": s, "cos": t3[s][0], "logit": t3[s][1], "lda": t3[s][2], "mlp": t3[s][3]}
                                          for s in ("seen", "unseen", "samecat")]), lines)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    reference_path = RUN / "h3/ref_lists/paco/prediction_test_pairs.tsv"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Required prediction comparison reference is missing: {reference_path}; regenerate it with lists_ref.py")
    reference_pairs = sorted(reference_path.read_text().splitlines())

    def prediction_rows(p):
        lines = [f"{s_}\t{int(ia)}_{int(aa)}\t{int(ib)}_{int(ab)}\t{int(y)}\t{k_}" for s_, ia, aa, ib, ab, y, k_ in
                 p[["split_name", "image_id_a", "ann_id_a", "image_id_b", "ann_id_b", "label", "test_kind"]].itertuples(index=False)]
        return sorted(lines), len(lines)

    ps = {}
    for nm, d in (("unified", full), ("last_layer", E / "last_layer/frozen/material/paco/minimax_h3"), ("layerwise_lda", lwd)):
        p = pd.read_parquet(d / "predictions.parquet")
        for ro in sorted(p.readout.unique()):
            ps[f"{nm}/{ro}"] = prediction_rows(p[p.readout == ro])
        sm = json.loads((d / "summary.json").read_text())
        ps[f"{nm}/summary"] = [sm["n_pairs_S1"], sm["n_pairs_S2uu"], sm["n_pairs_S3"], sm["pair_set_differs"], sm["n_extra_dropped_own_invalid"]]
    nfb = set()
    for k in keys:
        kd = E / "layerwise/minimax_h3/mlp" / k
        if all((kd / sp / "predictions.parquet").is_file() for sp in SPL):
            p = pd.concat([pd.read_parquet(kd / sp / "predictions.parquet") for sp in SPL], ignore_index=True)
            ps[f"mlp/{k}"] = prediction_rows(p)
            for sp in SPL:
                u = json.loads((kd / sp / "unit.json").read_text())
                nfb.add((u.get("n_fallback_valid"), u.get("pair_set_differs"), u.get("n_extra_dropped_own_invalid")))
    bad = [k for k, v in ps.items() if not k.endswith("/summary") and v[0] != reference_pairs]
    bads = [k for k, v in ps.items() if k.endswith("/summary") and v != [13893, 11658, 9686, False, 0]]
    checks["test_pairs_vs_dinov3_mae"] = {"n_readouts_checked": sum(not k.endswith("/summary") for k in ps), "mismatch": bad,
                                              "summary_mismatch": bads, "mlp_unit_flags": sorted(map(str, nfb)),
                                              "reference_pairs_available": True}
    if bad or bads or nfb != {(9938, False, 0)}:
        fails.append(f"some readouts have test pairs different from DINOv3/MAE: {bad} {bads} {nfb}")
    checks["fails"] = fails
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1, default=float, ensure_ascii=False))
    print(json.dumps(checks, indent=1, default=float, ensure_ascii=False))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
