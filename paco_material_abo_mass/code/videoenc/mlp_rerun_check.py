"""Where do MLP readout differences come from: on the same old-subset features (original-rule 4-layer store) with the same seeds,
run the MLP readout twice (A, B) and compare A vs B and A/B vs the 2026-11-05 results. Record only; never blocks later tasks
(always returns 0; errors are written into the result).
Layers = layers of the MLP units that repro_check.json reports as not reproduced within 1e-6; if none, the last layer.
usage: python mlp_rerun_check.py --model m --rp <results/paco_repro_m> --feat <features/m/orig4> --last L28
"""
import argparse, json, os, subprocess, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repro_check import cmp_csv, cmp_pred, OLD

V = Path(__file__).resolve().parents[1]
SPL = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--rp", required=True)
    ap.add_argument("--feat", required=True); ap.add_argument("--last", required=True); a = ap.parse_args()
    rp = Path(a.rp); out = {"model": a.model}
    try:
        rc = json.loads((rp / "repro_check.json").read_text())
        keys = sorted({u.split("/")[0] for u in rc.get("mlp_units_not_within_1e-6", [])}) or [a.last]
        out["keys"] = keys
        for run in ("A", "B"):
            r = subprocess.run(["bash", str(Path(os.environ["SUPP_CODE"]) / "videoenc" / "run_mlp.sh"), a.model, a.feat, str(rp / f"mlp_rerun_{run}"), ",".join(keys)])
            out[f"rc_{run}"] = r.returncode
        nA, nB, nO = rp / "mlp_rerun_A/paco" / a.model, rp / "mlp_rerun_B/paco" / a.model, OLD / "A_material_mlp/paco" / a.model
        nR = rp / "mlp/paco" / a.model
        comp = {}
        for k in keys:
            for sp in SPL:
                u = f"{k}/{sp}"; e = {}
                for tag, x, y in (("A_vs_B", nA, nB), ("A_vs_old", nA, nO), ("B_vs_old", nB, nO), ("repro_vs_old", nR, nO), ("A_vs_repro", nA, nR)):
                    c = cmp_csv(x / u / "metrics.csv", y / u / "metrics.csv"); p = cmp_pred(x / u / "predictions.parquet", y / u / "predictions.parquet")
                    e[tag] = {"metric_maxdiff": max(c.get("maxdiff", {"x": float("nan")}).values()), "bacc_maxdiff": c.get("maxdiff", {}).get("bacc"),
                              "score_maxdiff": p.get("score_maxdiff"), "pred_mismatch": p.get("pred_mismatch")}
                comp[u] = e
        out["units"] = comp
        for tag in ("A_vs_B", "A_vs_old", "B_vs_old", "repro_vs_old", "A_vs_repro"):
            out[f"max_{tag}"] = {"score": max(v[tag]["score_maxdiff"] for v in comp.values()),
                                 "metric": max(v[tag]["metric_maxdiff"] for v in comp.values()),
                                 "pred_mismatch": sum(v[tag]["pred_mismatch"] for v in comp.values())}
    except Exception:
        out["error"] = traceback.format_exc()
    (rp / "mlp_rerun_check.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "units"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
