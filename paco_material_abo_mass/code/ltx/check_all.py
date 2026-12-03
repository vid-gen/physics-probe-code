#!/usr/bin/env python
"""Final LTX-2.5 check: all compare/*.json must PASS -> RES/ALL_OK (else RES/NOT_OK); writes RES/summary/.
Layerwise numbers use a verbatim copy of paper_runs_20261106_layerwise/H/bin/summarize_H.py (mass(), paco()), with T2
pointed at each variant root in-process.  CIs: frozen readout.ci (mass: per-image bootstrap; material: image-cluster
bootstrap on the unseen-material test pairs of folds 0-2), B=2000, seed 0."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ["DATA_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "lw"))
import compare as K
RES = K.RES
OUT = RES / "summary"; OUT.mkdir(parents=True, exist_ok=True)

EXPECT = ["mass_v2f", "paco_v2f_repro", "paco_v2f_full", "paco_v2f_valid4", "mass_mlp_v1", "mlp_v2f_paco_repro", "mlp_v2f_paco_full",
          "lw_mass_ridge", "lw_mass_mlp", "lw_paco_repro", "lw_paco_mlp_repro", "lw_paco_full", "lw_paco_mlp_full"]
res = {}
bad = []
for n in EXPECT:
    f = RES / "compare" / f"{n}.json"
    if not f.is_file():
        bad.append(f"{n}: missing"); continue
    j = json.loads(f.read_text()); res[n] = j
    if not j.get("PASS"):
        bad.append(f"{n}: FAIL")

from mass_probe.v2_fair.readout.ci import DyadicFoldBootstrap, mass_mae_ci


def mass_ci(d: Path):
    k = json.loads((d / "selected.json").read_text())["selected_key"]
    p = pd.read_parquet(d / f"keys/{k}/predictions_per_image.parquet")
    o = {"key": k}
    for proto in ("in_domain_test", "loco"):
        q = p[p.protocol == proto].sort_values("row_id", kind="stable")
        c = mass_mae_ci(q["abs_err_log2"].to_numpy(np.float64))
        o[proto] = {"mae_log2": c.point, "ci95": [c.lo, c.hi], "n": c.n}
    return o


def uu_ci(pred: Path, readout="R3"):
    p = pd.read_parquet(pred)
    p = p[(p.readout == readout) & (p.test_kind == "unseen_unseen") & (p.fold.isin([0, 1, 2]))].sort_values(["fold", "pair_id"], kind="stable")
    b = DyadicFoldBootstrap(p.image_id_a.astype(str).to_numpy(), p.image_id_b.astype(str).to_numpy(), p.fold.to_numpy(), p.label.to_numpy())
    c = b.ci(p.pred.to_numpy())
    return {"bacc": c.point, "ci95": [c.lo, c.hi], "n_pairs": c.n}


summ = {"bad": bad, "ci": {}}
try:
    summ["ci"]["mass_v2f_new"] = mass_ci(RES / "v2f_mass/mass136/ltx25_22b")
    summ["ci"]["mass_v2f_old"] = mass_ci(K.V / "mass136/ltx25_22b")
    for v in ("repro", "full"):
        summ["ci"][f"paco_v2f_{v}_R3_unseen"] = uu_ci(RES / f"v2f_paco_{v}/material/paco/ltx25_22b/predictions.parquet")
    summ["ci"]["paco_v2f_old_R3_unseen"] = uu_ci(K.V / "material/paco/ltx25_22b/predictions.parquet")
except Exception as e:
    summ["ci_error"] = repr(e)

import summarize_H as S
lw = {}
for name, root, task in (("lw_mass", RES / "lw_mass", "abo_mass"), ("lw_paco_repro", RES / "lw_paco_repro", "paco_material"),
                         ("lw_paco_full", RES / "lw_paco_full", "paco_material")):
    S.T2 = root
    base = root / f"results/{task}/ltx25_22b"
    if task == "abo_mass":
        keys = sorted({p.parent.name for p in base.glob("mlp*/*/metrics.json")}, key=S.layer_of)
    else:
        keys = sorted({p.name for p in (base / "mlp").iterdir() if p.is_dir()}, key=S.layer_of) if (base / "mlp").is_dir() else []
    S.keys_of = lambda m, t, _k=keys: _k
    rows = []
    try:
        o = (S.mass if task == "abo_mass" else S.paco)("ltx25_22b", rows)
        (base / "layerwise.json").write_text(json.dumps(o, indent=1, default=float))
        pd.DataFrame(rows).to_csv(OUT / f"{name}_long.csv", index=False)
        sel = {}
        for ro, sk in (("ridge", "ridge_selected"), ("mlp", "mlp_selected"), ("lda", "lda_selected")):
            k = o.get(sk)
            if k and k in o["layers"] and ro in o["layers"][k]:
                sel[ro] = {"key": k, **o["layers"][k][ro]}
        last = [k for k in o["layers"] if S.layer_of(k) == 48]
        if last:
            sel["last_layer"] = {"key": last[0], **o["layers"][last[0]]}
        lw[name] = sel
    except Exception as e:
        lw[name] = {"error": repr(e)}
summ["layerwise"] = lw
summ["compare"] = {n: {k: v for k, v in j.items() if k in ("PASS", "selected_key", "summary", "summary_R4", "old_summary_R4", "key",
                                                            "a_summary_new", "a_summary_old", "max_abs_diff", "best_new", "best_old",
                                                            "fallback", "selected_new", "selected_old", "n_extra_dropped_own_invalid")}
                   for n, j in res.items()}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
for f in ("ALL_OK", "NOT_OK"):
    (RES / f).unlink(missing_ok=True)
if bad:
    (RES / "NOT_OK").write_text("\n".join(bad) + "\n")
    print("NOT_OK", bad); sys.exit(1)
(RES / "ALL_OK").write_text("ok\n")
print("ALL_OK")
