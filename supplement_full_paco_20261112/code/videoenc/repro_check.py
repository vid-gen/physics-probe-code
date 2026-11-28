"""Old valid-subset reproduction check: frozen readout + material MLP of the new pipeline (original-rule store, fallback off),
compared item by item with the 2026-11-05 results.
Pass conditions:
  Deterministic readouts (frozen readout: cosine / logistic regression / LDA, layer selection): same selected layer; max difference of
  all numeric metrics and per-pair scores <= TOL (1e-6); identical pair ids.
  MLP readout: identical pair ids; differences recorded as is (scores, metrics, number of pairs with a different decision);
  passes if the max metric difference <= MLP_TOL (0.005).
usage: python repro_check.py --model m --new-frozen <out-root> --new-mlp <mlp-out> --keys L10,L20,L30,L40 --out <json>
exit code: 0 pass; 3 fail (if <out>.OVERRIDE exists, override is recorded and 0 is returned)
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

OLD = Path(os.environ["DATA_ROOT"]) / "paper_runs_20261105/results"
NUM = ["threshold", "n_pairs", "n_images", "n_dropped", "accuracy", "mean_score", "bacc", "auroc", "positive_rate",
       "val_bacc", "val_auroc", "C"]
IDX = ["key", "split_name", "fold", "test_kind", "group", "readout"]

def cmp_csv(a: Path, b: Path):
    A, B = pd.read_csv(a), pd.read_csv(b)
    if len(A) != len(B):
        return {"ok": False, "why": f"rows {len(A)} vs {len(B)}"}
    idx = [c for c in IDX if c in A.columns]
    A = A.sort_values(idx, kind="stable").reset_index(drop=True); B = B.sort_values(idx, kind="stable").reset_index(drop=True)
    if not A[idx].astype(str).equals(B[idx].astype(str)):
        return {"ok": False, "why": "index columns differ"}
    out = {"ok": True, "rows": len(A), "maxdiff": {}}
    for c in NUM:
        if c in A.columns:
            x, y = A[c].to_numpy(float), B[c].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.where(both_nan, 0.0, np.abs(x - y))
            out["maxdiff"][c] = float(np.nanmax(d)) if d.size else 0.0
            if np.isnan(d).any():
                out["ok"] = False
    if "combo" in A.columns and not A["combo"].astype(str).equals(B["combo"].astype(str)):
        out["ok"] = False; out["why"] = "selected MLP combo differs"
    return out

def cmp_pred(a: Path, b: Path):
    A, B = pd.read_parquet(a), pd.read_parquet(b)
    k = [c for c in ("readout", "split_name", "fold", "test_kind", "pair_id") if c in A.columns]
    A = A.sort_values(k, kind="stable").reset_index(drop=True); B = B.sort_values(k, kind="stable").reset_index(drop=True)
    if len(A) != len(B) or not A[k].astype(str).equals(B[k].astype(str)):
        return {"ok": False, "why": f"pair ids differ ({len(A)} vs {len(B)})"}
    d = np.abs(A["score"].to_numpy(float) - B["score"].to_numpy(float))
    return {"ok": True, "rows": len(A), "score_maxdiff": float(d.max()), "pred_mismatch": int((A["pred"] != B["pred"]).sum()),
            "label_equal": bool((A["label"] == B["label"]).all())}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--new-frozen", required=True)
    ap.add_argument("--new-mlp", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--mlp-tol", type=float, default=0.005); a = ap.parse_args()
    m = a.model; tol = a.tol
    rep = {"model": m, "tol": tol, "frozen": {}, "mlp": {}}
    nf = Path(a.new_frozen) / "material/paco" / m; of = OLD / "A_v2f/material/paco" / m
    sn, so = json.loads((nf / "summary.json").read_text()), json.loads((of / "summary.json").read_text())
    rep["frozen"]["selected_key"] = [sn["selected_key"], so["selected_key"]]
    sd = {k: abs(float(sn[k]) - float(so[k])) for k in so if isinstance(so[k], (int, float)) and not isinstance(so[k], bool) and k in sn
          and k not in ("final_readout_seconds",)}
    rep["frozen"]["summary_maxdiff"] = max(sd.values()); rep["frozen"]["summary_worst"] = max(sd, key=sd.get)
    rep["frozen"]["summary_flags"] = {k: [sn.get(k), so.get(k)] for k in ("pair_set_differs", "n_extra_dropped_own_invalid",
                                                                         "n_own_invalid", "n_pairs_S1", "n_pairs_S2uu", "n_pairs_S3")}
    rep["frozen"]["metrics"] = cmp_csv(nf / "metrics.csv", of / "metrics.csv")
    rep["frozen"]["metrics_R3_allkeys"] = cmp_csv(nf / "metrics_R3_allkeys.csv", of / "metrics_R3_allkeys.csv")
    rep["frozen"]["predictions"] = cmp_pred(nf / "predictions.parquet", of / "predictions.parquet")
    ok = (sn["selected_key"] == so["selected_key"]) and rep["frozen"]["summary_maxdiff"] <= tol
    ok &= all(v[0] == v[1] for v in rep["frozen"]["summary_flags"].values())
    for t in ("metrics", "metrics_R3_allkeys"):
        r = rep["frozen"][t]; ok &= r["ok"] and all(v <= tol for kk, v in r["maxdiff"].items())
    r = rep["frozen"]["predictions"]; ok &= r["ok"] and r["score_maxdiff"] <= tol and r["pred_mismatch"] == 0
    nm, om = Path(a.new_mlp) / "paco" / m, OLD / "A_material_mlp/paco" / m
    for key in a.keys.split(","):
        for sp in ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3"):
            u = f"{key}/{sp}"
            if not (nm / u / "DONE").is_file() or not (om / u / "DONE").is_file():
                rep["mlp"][u] = {"ok": False, "why": "missing DONE"}; ok = False; continue
            c = cmp_csv(nm / u / "metrics.csv", om / u / "metrics.csv")
            p = cmp_pred(nm / u / "predictions.parquet", om / u / "predictions.parquet")
            rep["mlp"][u] = {"metrics": c, "predictions": p}
            mlp_ok = c["ok"] and p["ok"] and all(v <= a.mlp_tol for v in c["maxdiff"].values())
            rep["mlp"][u]["within_1e-6"] = bool(all(v <= tol for v in c["maxdiff"].values()) and p["score_maxdiff"] <= tol and p["pred_mismatch"] == 0)
            ok &= mlp_ok
    rep["mlp_score_maxdiff"] = max([v["predictions"].get("score_maxdiff", np.inf) for v in rep["mlp"].values() if "predictions" in v] or [np.inf])
    rep["mlp_metric_maxdiff"] = max([max(v["metrics"].get("maxdiff", {"x": np.inf}).values()) for v in rep["mlp"].values() if "metrics" in v] or [np.inf])
    rep["mlp_tol"] = a.mlp_tol
    rep["mlp_units_not_within_1e-6"] = [u for u, v in rep["mlp"].items() if not v.get("within_1e-6", False)]
    rep["mlp_pred_mismatch_total"] = int(sum(v["predictions"].get("pred_mismatch", 0) for v in rep["mlp"].values() if "predictions" in v))
    rep["PASS"] = bool(ok)
    ov = Path(a.out + ".OVERRIDE")
    rep["override"] = ov.is_file()
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({"PASS": rep["PASS"], "override": rep["override"], "selected": rep["frozen"]["selected_key"],
                      "frozen_summary_maxdiff": rep["frozen"]["summary_maxdiff"],
                      "frozen_pred_score_maxdiff": rep["frozen"]["predictions"].get("score_maxdiff"),
                      "mlp_score_maxdiff": rep["mlp_score_maxdiff"], "mlp_metric_maxdiff": rep["mlp_metric_maxdiff"],
                      "mlp_units_not_within_1e-6": rep["mlp_units_not_within_1e-6"], "mlp_pred_mismatch_total": rep["mlp_pred_mismatch_total"]}, default=float))
    return 0 if (ok or ov.is_file()) else 3

if __name__ == "__main__":
    sys.exit(main())
