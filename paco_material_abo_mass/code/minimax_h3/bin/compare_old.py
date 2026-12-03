"""Old-subset reproduction check: readout of the new pipeline (re-extracted features + original rule + old protocol) vs
the old results of 2026-10-19, compared item by item.
usage: python compare_old.py --new <.../material/paco/minimax_h3> --old <old dir> --out <json>"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def num_diff(a: pd.DataFrame, b: pd.DataFrame, keys):
    m = a.merge(b, on=keys, how="outer", suffixes=("_new", "_old"), indicator=True)
    out = {"n_new": len(a), "n_old": len(b), "n_unmatched": int((m["_merge"] != "both").sum())}
    mx = {}
    for c in a.columns:
        if c in keys or c + "_new" not in m or not np.issubdtype(a[c].dtype, np.number):
            continue
        x, y = m[c + "_new"].to_numpy(float), m[c + "_old"].to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        nanmis = int((np.isfinite(x) != np.isfinite(y)).sum())
        mx[c] = {"max_abs": float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0, "nan_mismatch": nanmis}
    out["cols"] = mx
    out["max_abs_all"] = max([v["max_abs"] for v in mx.values()] + [0.0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N, O = Path(a.new), Path(a.old)
    res = {"new": str(N), "old": str(O)}
    sn, so = json.loads((N / "summary.json").read_text()), json.loads((O / "summary.json").read_text())
    res["selected_key"] = [sn["selected_key"], so["selected_key"]]
    res["selected_equal"] = sn["selected_key"] == so["selected_key"]
    sd = {}
    for k, v in so.items():
        if isinstance(v, float) and k != "final_readout_seconds":
            sd[k] = abs(float(sn.get(k, np.nan)) - v)
        elif isinstance(v, (int, str, bool)) and k not in ("union_path",):
            if sn.get(k) != v:
                sd[k] = f"new={sn.get(k)!r} old={v!r}"
    res["summary_diffs"] = sd
    res["summary_max_abs"] = max([v for v in sd.values() if isinstance(v, float)] + [0.0])
    cn, co = pd.read_csv(N / "candidates.csv"), pd.read_csv(O / "candidates.csv")
    res["candidates"] = num_diff(cn.drop(columns=[c for c in ("seconds",) if c in cn]), co.drop(columns=[c for c in ("seconds",) if c in co]), ["key"])
    mn, mo = pd.read_csv(N / "metrics.csv"), pd.read_csv(O / "metrics.csv")
    kc = [c for c in mn.columns if not np.issubdtype(mn[c].dtype, np.number) or c in ("fold",)]
    res["metrics"] = num_diff(mn, mo, kc)
    an, ao = pd.read_csv(N / "metrics_R3_allkeys.csv"), pd.read_csv(O / "metrics_R3_allkeys.csv")
    ka = [c for c in an.columns if not np.issubdtype(an[c].dtype, np.number) or c in ("fold",)]
    res["metrics_R3_allkeys"] = num_diff(an, ao, ka)
    hn, ho = pd.read_csv(N / "hyperparams.csv"), pd.read_csv(O / "hyperparams.csv")
    kh = [c for c in ("split_name", "readout") if c in hn]
    res["hyperparams"] = num_diff(hn.drop(columns=["extra"], errors="ignore"), ho.drop(columns=["extra"], errors="ignore"), kh)
    pn, po = pd.read_parquet(N / "predictions.parquet"), pd.read_parquet(O / "predictions.parquet")
    kp = ["split_name", "readout", "test_kind", "pair_id", "fold"]
    m = pn.merge(po, on=kp, how="outer", suffixes=("_new", "_old"), indicator=True)
    both = m["_merge"] == "both"
    res["predictions"] = {"n_new": len(pn), "n_old": len(po), "n_unmatched": int((~both).sum()),
                          "score_max_abs": float(np.abs(m.loc[both, "score_new"] - m.loc[both, "score_old"]).max()),
                          "pred_mismatch": int((m.loc[both, "pred_new"] != m.loc[both, "pred_old"]).sum()),
                          "label_mismatch": int((m.loc[both, "label_new"] != m.loc[both, "label_old"]).sum())}
    worst = max(res["summary_max_abs"], res["candidates"]["max_abs_all"], res["metrics"]["max_abs_all"],
                res["metrics_R3_allkeys"]["max_abs_all"])
    res["worst_metric_abs_diff"] = worst
    aux = ("auroc", "val_auroc")
    nonaux = max([v["max_abs"] for sec in ("candidates", "metrics", "metrics_R3_allkeys", "hyperparams")
                  for c, v in res[sec]["cols"].items() if c not in aux] + [res["summary_max_abs"]])
    auxmax = max([v["max_abs"] for sec in ("candidates", "metrics", "metrics_R3_allkeys", "hyperparams")
                  for c, v in res[sec]["cols"].items() if c in aux] + [0.0])
    res["max_abs_excluding_auroc"] = nonaux
    res["auroc_max_abs"] = auxmax
    exact_tables = (res["selected_equal"] and nonaux <= 1e-6 and res["predictions"]["n_unmatched"] == 0
                    and res["predictions"]["pred_mismatch"] == 0 and res["predictions"]["score_max_abs"] <= 1e-9)
    res["verdict"] = "BITWISE_OR_1e-6" if worst <= 1e-6 and exact_tables else ("TABLE_METRICS_EXACT" if exact_tables else None) or ("BITWISE_OR_1e-6" if worst <= 1e-6 and res["selected_equal"] and res["predictions"]["n_unmatched"] == 0
                      else ("SMALL_DIFF" if res["selected_equal"] and worst <= 5e-3 else "DIFFERENT"))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("selected_key", "summary_max_abs", "worst_metric_abs_diff", "verdict")}, default=str))
    print("predictions", res["predictions"])


if __name__ == "__main__":
    main()
