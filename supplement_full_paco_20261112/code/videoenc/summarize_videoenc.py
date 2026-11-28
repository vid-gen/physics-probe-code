"""Summarize the PACO material results of one model (full = fallback-rule store; old = the 2026-11-05 results), same protocol as the old tables:
  on the selected layer (validation, mean of the R3 4-fold unseen-material validation): cosine (R0) / logistic regression (R1) / LDA (R3) / MLP (R4)
  x seen (S1) / unseen (S2 unseen-unseen, mean of PACO folds 0-2) / same category (S3);
  R3 and R4 on each of the 4 candidate layers; 95% confidence interval = image-clustered bootstrap of the frozen readout.ci (B=2000, seed 0),
  same as the published CI script.
usage: python summarize_videoenc.py --model m --frozen <out-root> --mlp <mlp-out> --keys ... --out-dir <dir> [--old-frozen ... --old-mlp ...]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["DATA_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
from mass_probe.v2_fair.readout.ci import DyadicFoldBootstrap
UU = (0, 1, 2)
SPLITS = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")

def boot(p):
    b = DyadicFoldBootstrap(p.image_id_a.astype(str).to_numpy(), p.image_id_b.astype(str).to_numpy(), p.fold.to_numpy(), p.label.to_numpy())
    return b.ci(p.pred.to_numpy())

def sel_frozen(p, which):
    if which == "seen":
        p = p[p.split_name == "S1"]
    elif which == "unseen":
        p = p[(p.test_kind == "unseen_unseen") & (p.fold.isin(UU))]
    else:
        p = p[p.split_name == "S3"]
    return p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)

def mlp_preds(base, key, which):
    if which == "seen":
        return pd.read_parquet(base / key / "S1/predictions.parquet")
    if which == "same_cat":
        return pd.read_parquet(base / key / "S3/predictions.parquet")
    parts = [pd.read_parquet(base / key / f"S2_f{k}/predictions.parquet") for k in UU]
    p = pd.concat([q[q.test_kind == "unseen_unseen"] for q in parts], ignore_index=True)
    return p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)

def mlp_bacc(base, key):
    out = {}
    s1 = pd.read_csv(base / key / "S1/metrics.csv"); out["seen"] = float(s1[s1.group == "all"].bacc.iloc[0])
    s3 = pd.read_csv(base / key / "S3/metrics.csv"); out["same_cat"] = float(s3[s3.group == "all"].bacc.iloc[0])
    uu = []
    for k in UU:
        r = pd.read_csv(base / key / f"S2_f{k}/metrics.csv"); r = r[(r.group == "all") & (r.test_kind == "unseen_unseen")]
        uu.append(float(r.bacc.iloc[0]))
    out["unseen"] = float(np.mean(uu))
    return out

def collect(model, frozen, mlp, keys, with_ci):
    d = Path(frozen) / "material/paco" / model
    s = json.loads((d / "summary.json").read_text()); key = s["selected_key"]
    row = {"model": model, "selected_key": key, "pair_set_differs": s["pair_set_differs"], "n_extra_dropped_own_invalid": s["n_extra_dropped_own_invalid"],
           "n_own_invalid": s["n_own_invalid"], "n_pairs_seen": s["n_pairs_S1"], "n_pairs_unseen": s["n_pairs_S2uu"], "n_pairs_same_cat": s["n_pairs_S3"]}
    for ro, tag in (("R0", "cos"), ("R1", "logreg"), ("R3", "lda")):
        row[f"seen_{tag}"] = s[f"S1_{ro}_bacc"]; row[f"unseen_{tag}"] = s[f"S2uu_{ro}_mean"]; row[f"same_cat_{tag}"] = s[f"S3_{ro}_bacc"]
    mb = mlp_bacc(Path(mlp) / "paco" / model, key)
    for w in ("seen", "unseen", "same_cat"):
        row[f"{w}_mlp"] = mb[w]
    ci = {}
    if with_ci:
        P = pd.read_parquet(d / "predictions.parquet")
        for ro, tag in (("R3", "lda"), ("R0", "cos"), ("R1", "logreg")):
            for w in ("seen", "unseen", "same_cat"):
                c = boot(sel_frozen(P[P.readout == ro], w)); ci[f"{w}_{tag}"] = (c.point, c.lo, c.hi)
        for w in ("seen", "unseen", "same_cat"):
            c = boot(mlp_preds(Path(mlp) / "paco" / model, key, w)); ci[f"{w}_mlp"] = (c.point, c.lo, c.hi)
    per = []
    A = pd.read_csv(d / "metrics_R3_allkeys.csv"); A = A[A.group == "all"]
    for k in keys:
        a = A[A.key == k]
        r = {"key": k, "selected": k == key, "lda_seen": float(a[a.split_name == "S1"].bacc.iloc[0]),
             "lda_unseen": float(a[(a.test_kind == "unseen_unseen") & a.fold.isin(UU)].bacc.mean()),
             "lda_same_cat": float(a[a.split_name == "S3"].bacc.iloc[0])}
        m = mlp_bacc(Path(mlp) / "paco" / model, k)
        r.update({"mlp_seen": m["seen"], "mlp_unseen": m["unseen"], "mlp_same_cat": m["same_cat"]})
        per.append(r)
    return row, ci, per

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--frozen", required=True)
    ap.add_argument("--mlp", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--old-frozen", default=str(ROOT / "paper_runs_20261105/results/A_v2f"))
    ap.add_argument("--old-mlp", default=str(ROOT / "paper_runs_20261105/results/A_material_mlp")); a = ap.parse_args()
    keys = a.keys.split(","); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    new, ci, per = collect(a.model, a.frozen, a.mlp, keys, True)
    old, _, per_old = collect(a.model, a.old_frozen, a.old_mlp, keys, False)
    rows = []
    for k in new:
        if k == "model":
            continue
        rows.append({"field": k, "new_full": new[k], "old_subset": old.get(k)})
    pd.DataFrame(rows).to_csv(out / "selected_row_new_vs_old.csv", index=False)
    pd.DataFrame([{"which": w, "point": v[0], "lo": v[1], "hi": v[2]} for w, v in ci.items()]).to_csv(out / "ci_bootstrap2000.csv", index=False)
    pl = pd.DataFrame(per); po = pd.DataFrame(per_old).add_suffix("_old").rename(columns={"key_old": "key"})
    pl.merge(po, on="key").to_csv(out / "per_layer_new_vs_old.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"new_full": new, "old_subset": old, "ci": ci, "per_layer": per, "per_layer_old": per_old}, indent=1, default=float))
    f = lambda x: f"{x:.3f}"
    lines = [f"{a.model}  PACO material (balanced accuracy; seen / unseen (mean of folds 0-2) / same category)  selected layer new={new['selected_key']} old={old['selected_key']}",
             f"  test pairs new {new['n_pairs_seen']}/{new['n_pairs_unseen']}/{new['n_pairs_same_cat']}  old {old['n_pairs_seen']}/{old['n_pairs_unseen']}/{old['n_pairs_same_cat']}"]
    for w in ("seen", "unseen", "same_cat"):
        lines.append(f"  {w:9s} new cos/logreg/LDA/MLP = " + "/".join(f(new[f'{w}_{t}']) for t in ("cos", "logreg", "lda", "mlp"))
                     + "   old = " + "/".join(f(old[f'{w}_{t}']) for t in ("cos", "logreg", "lda", "mlp"))
                     + f"   LDA 95%CI [{f(ci[f'{w}_lda'][1])}, {f(ci[f'{w}_lda'][2])}]")
    for r, o in zip(per, per_old):
        lines.append(f"  {r['key']}{'*' if r['selected'] else ' '} LDA {f(r['lda_seen'])}/{f(r['lda_unseen'])}/{f(r['lda_same_cat'])}  MLP {f(r['mlp_seen'])}/{f(r['mlp_unseen'])}/{f(r['mlp_same_cat'])}"
                     f"   | old LDA {f(o['lda_seen'])}/{f(o['lda_unseen'])}/{f(o['lda_same_cat'])}  MLP {f(o['mlp_seen'])}/{f(o['mlp_unseen'])}/{f(o['mlp_same_cat'])}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    main()
