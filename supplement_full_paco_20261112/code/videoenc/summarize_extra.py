"""Summaries under the remaining protocols (one-to-one with DINOv3/MAE):
  last layer: protocol of image-encoder Table 4 -- cosine / logistic regression / LDA on the last layer (frozen readout, store holds
        only the last layer) + MLP (last-layer units) x seen / unseen / same category;
  layer-wise: protocol of the layer-wise probing run -- LDA and MLP on every layer, layer selected on validation (LDA = mean of the
        frozen readout's own 4-fold unseen-material validation; MLP = by (validation S2 mean desc, validation S1 desc, layer asc),
        same as the layer-wise summary script);
  sensitivity: at least 4 hard cells (rule unchanged, no fallback, drop set material_invalid_union_v2_valid4.json, LDA only);
        actual instance and pair counts are reported as is (this model's own extra invalid instances make the pair set differ
        from the main table).
usage: python summarize_extra.py --model m --root <results/paco_full_m> --last L40 --nlayers 40
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
from mass_probe.v2_fair.readout.ci import DyadicFoldBootstrap
UU = (0, 1, 2)
SPL = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")


def lay(k):
    return int(re.match(r"L(\d+)", k).group(1))


def mlp_unit(kd):
    val, tst = {}, {}
    for s in SPL:
        mt = pd.read_csv(kd / s / "metrics.csv"); mt = mt[mt["group"] == "all"]
        val[s] = float(mt["val_bacc"].iloc[0])
        if s == "S1":
            tst["seen"] = float(mt["bacc"].iloc[0])
        elif s == "S3":
            tst["same_cat"] = float(mt["bacc"].iloc[0])
        elif int(s[-1]) in UU:
            tst.setdefault("_uu", []).append(float(mt[mt["test_kind"] == "unseen_unseen"]["bacc"].iloc[0]))
    return {"val_S2_mean": float(np.mean([val[f"S2_f{i}"] for i in range(4)])), "val_S1": val["S1"],
            "seen": tst["seen"], "unseen": float(np.mean(tst["_uu"])), "same_cat": tst["same_cat"]}


def frozen_summary(d):
    s = json.loads((d / "summary.json").read_text())
    out = {"selected_key": s["selected_key"], "pair_set_differs": s["pair_set_differs"], "n_extra_dropped_own_invalid": s["n_extra_dropped_own_invalid"],
           "n_drop_union": (s.get("drop") or {}).get("n_drop_instances"), "n_pairs_seen": s["n_pairs_S1"], "n_pairs_unseen": s["n_pairs_S2uu"],
           "n_pairs_same_cat": s["n_pairs_S3"]}
    for ro, tag in (("R0", "cos"), ("R1", "logreg"), ("R3", "lda")):
        if f"S1_{ro}_bacc" in s:
            out.update({f"seen_{tag}": s[f"S1_{ro}_bacc"], f"unseen_{tag}": s[f"S2uu_{ro}_mean"], f"same_cat_{tag}": s[f"S3_{ro}_bacc"]})
    return out


def ci_lda(d, which):
    p = pd.read_parquet(d / "predictions.parquet"); p = p[p.readout == "R3"]
    p = p[p.split_name == "S1"] if which == "seen" else (p[p.split_name == "S3"] if which == "same_cat" else p[(p.test_kind == "unseen_unseen") & p.fold.isin(UU)])
    p = p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)
    c = DyadicFoldBootstrap(p.image_id_a.astype(str).to_numpy(), p.image_id_b.astype(str).to_numpy(), p.fold.to_numpy(), p.label.to_numpy()).ci(p.pred.to_numpy())
    return [c.point, c.lo, c.hi]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--last", required=True); ap.add_argument("--nlayers", type=int, required=True); a = ap.parse_args()
    m, R = a.model, Path(a.root); out = {"model": m}
    mlp = R / "mlp/paco" / m
    ll = frozen_summary(R / "lastlayer/material/paco" / m)
    assert ll["selected_key"] == a.last
    mu = mlp_unit(mlp / a.last)
    ll.update({"seen_mlp": mu["seen"], "unseen_mlp": mu["unseen"], "same_cat_mlp": mu["same_cat"]})
    out["last_layer"] = ll
    fd = R / "layerwise/material/paco" / m
    cand = pd.read_csv(fd / "candidates.csv").set_index("key")
    A = pd.read_csv(fd / "metrics_R3_allkeys.csv"); A = A[A["group"] == "all"]
    layers = {}
    for k, g in A.groupby("key"):
        uu = g[(g["split_name"].str.startswith("S2")) & (g["test_kind"] == "unseen_unseen") & (g["fold"].isin(UU))]["bacc"]
        layers.setdefault(k, {})["lda"] = {"val_S2_mean": float(cand.loc[k, "val_bacc_R3_S2_mean"]), "val_S1": float(cand.loc[k, "val_bacc_R3_S1"]),
                                           "seen": float(g[g["split_name"] == "S1"]["bacc"].iloc[0]), "unseen": float(uu.mean()),
                                           "same_cat": float(g[g["split_name"] == "S3"]["bacc"].iloc[0])}
    for kd in sorted(mlp.iterdir()):
        if all((kd / s / "DONE").is_file() for s in SPL):
            layers.setdefault(kd.name, {})["mlp"] = mlp_unit(kd)
    assert len(layers) == a.nlayers and all("mlp" in v and "lda" in v for v in layers.values()), "layerwise incomplete"
    fz = frozen_summary(fd)
    mk = sorted(((k, v["mlp"]) for k, v in layers.items()), key=lambda t: (-t[1]["val_S2_mean"], -t[1]["val_S1"], lay(t[0])))
    out["layerwise"] = {"lda_selected": fz["selected_key"], "lda": layers[fz["selected_key"]]["lda"], "frozen_selected_R0_R1_R3": fz,
                        "mlp_selected": mk[0][0], "mlp": mk[0][1], "mlp_selected_by_S1_val": sorted(mk, key=lambda t: (-t[1]["val_S1"], lay(t[0])))[0][0]}
    rows = [{"key": k, "layer": lay(k), "depth_pct": 100 * lay(k) / a.nlayers, "readout": ro, **v} for k, e in layers.items() for ro, v in e.items()]
    pd.DataFrame(rows).sort_values(["readout", "layer"]).to_csv(R / "summary/layerwise_all_layers.csv", index=False)
    v4 = R / "valid4/material/paco" / m
    s4 = frozen_summary(v4)
    s4["unseen_lda_ci"] = ci_lda(v4, "unseen")
    s4["n_own_invalid"] = json.loads((v4 / "summary.json").read_text())["n_own_invalid"]
    out["valid4"] = s4
    (R / "summary").mkdir(exist_ok=True)
    (R / "summary/extra_summary.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda x: f"{x:.3f}"
    L = [f"{m} last layer {a.last} (seen/unseen/same category; cosine/logreg/LDA/MLP):"]
    for w in ("seen", "unseen", "same_cat"):
        L.append(f"  {w:9s} " + "/".join(f(ll[f'{w}_{t}']) for t in ("cos", "logreg", "lda", "mlp")))
    lw = out["layerwise"]
    L.append(f"{m} layer-wise (all {a.nlayers} layers, validation layer selection): LDA picks {lw['lda_selected']} seen/unseen/same category {f(lw['lda']['seen'])}/{f(lw['lda']['unseen'])}/{f(lw['lda']['same_cat'])}; "
             f"MLP picks {lw['mlp_selected']} {f(lw['mlp']['seen'])}/{f(lw['mlp']['unseen'])}/{f(lw['mlp']['same_cat'])}")
    L.append(f"{m} at least 4 hard cells (no fallback): selected {s4['selected_key']} LDA unseen {f(s4['unseen_lda'])} [{f(s4['unseen_lda_ci'][1])}, {f(s4['unseen_lda_ci'][2])}] "
             f"seen {f(s4['seen_lda'])} same category {f(s4['same_cat_lda'])}; pairs {s4['n_pairs_unseen']}/{s4['n_pairs_seen']}/{s4['n_pairs_same_cat']}"
             f" (main table, DINOv3 etc.: 8012/9692/6738); drop set {s4['n_drop_union']} + {s4['n_extra_dropped_own_invalid']} extra own-invalid instances of this model")
    (R / "summary/extra_summary.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
