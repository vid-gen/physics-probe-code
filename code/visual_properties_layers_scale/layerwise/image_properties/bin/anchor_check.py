"""Anchor check: reproduce the previous round's numbers on the previous candidate keys before expanding.

usage: python anchor_check.py <mass|paco> <model>
mass: (1) frozen ridge per key: new results/abo_mass/<m>/ridge/mass136/<m>/candidates.csv vs previous candidates.csv,
          columns val_mae_log2 / report_in_domain_test_mae_log2 / report_loco_mae_log2 on common keys (expect ~0; tol 0.01);
      (2) MLP at the previous key (batched re-implementation) vs paper_runs_20261105 single_image_mass_mlp (in-domain / LOCO; tol 0.03).
paco: (1) R3 per key: val_bacc_R3_S2_mean / report_test_S1_R3 / report_test_S2uu_R3_mean on common keys (tol 0.01);
      (2) MLP R4 at the previous keys: bacc of every (split, test_kind, group=all) row (same code; tol 0.01).
writes results/<task>/<m>/anchor.json and ANCHOR_OK (or ANCHOR_FAIL) ; exit 0 either way when inputs exist.
"""
import os
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise"
OLD_MASS_KEY = {"dinov3_vitl16": "L24", "vjepa21_vitl": "L24", "qwen3vl_8b_vis": "L27", "ltx25_22b": "L29_s0.420",
                "vggt_1b": "enc", "cosmos25_2b": "L14_s0.255"}
OLD_PACO_R3 = {
    "dinov3_vitl16": T / "results/single_image_v2f/material/paco/dinov3_vitl16",
    "vjepa21_vitl": T / "results/single_image_v2f/material/paco/vjepa21_vitl",
    "qwen3vl_8b_vis": T / "results/single_image_v2f/material/paco/qwen3vl_8b_vis",
    "vggt_1b": Path(os.environ.get("PROBE_REPO", "")) / "results/v2_fair/material/paco/vggt_1b",
    "ltx25_22b": ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair/material/paco/ltx25_22b",
    "cosmos25_2b": Path(os.environ.get("OUTPUT_ROOT", "")) / "generative_sf/work/results/v2_fair/material/paco/cosmos25_2b",
}
TOL_EXACT, TOL_MLP = 0.01, 0.03


def mass(m):
    out = {"task": "mass", "model": m, "checks": []}
    new = pd.read_csv(T2 / f"results/abo_mass/{m}/ridge/mass136/{m}/candidates.csv").set_index("key")
    old = pd.read_csv(T / f"results/single_image_v2f/mass136/{m}/candidates.csv").set_index("key")
    common = sorted(set(new.index) & set(old.index))
    for c in ("val_mae_log2", "report_in_domain_test_mae_log2", "report_loco_mae_log2"):
        d = (new.loc[common, c] - old.loc[common, c]).abs()
        out["checks"].append({"what": f"ridge {c}", "keys": common, "max_abs_diff": float(d.max()),
                              "ok": bool(d.max() <= TOL_EXACT)})
    k = OLD_MASS_KEY[m]
    mm = json.loads((T2 / f"results/abo_mass/{m}/mlp/{k}/metrics.json").read_text())
    ff = T2 / f"results/abo_mass/{m}/mlp_full/{k}/metrics.json"
    if ff.is_file():
        mm["loco"] = json.loads(ff.read_text())["loco"]
    op = pd.read_csv(T / f"results/single_image_mass_mlp/{m}__{k}/metrics_pooled.csv")
    op = op[op["variant"] == "mlp_best"].set_index("protocol")["mae_log2"]
    for prot in ("in_domain_test", "loco"):
        if prot in mm:
            d = abs(mm[prot]["mae_log2"] - float(op[prot]))
            out["checks"].append({"what": f"mlp {prot} @ {k}", "new": mm[prot]["mae_log2"], "old": float(op[prot]),
                                  "abs_diff": d, "ok": bool(d <= TOL_MLP)})
    return out


def paco(m):
    out = {"task": "paco", "model": m, "checks": []}
    new = pd.read_csv(T2 / f"results/paco_material/{m}/frozen/material/paco/{m}/candidates.csv").set_index("key")
    old = pd.read_csv(OLD_PACO_R3[m] / "candidates.csv").set_index("key")
    common = sorted(set(new.index) & set(old.index))
    for c in ("val_bacc_R3_S2_mean", "report_test_S1_R3", "report_test_S2uu_R3_mean"):
        d = (new.loc[common, c] - old.loc[common, c]).abs()
        out["checks"].append({"what": f"R3 {c}", "keys": common, "max_abs_diff": float(d.max()),
                              "ok": bool(d.max() <= TOL_EXACT)})
    od = T / f"results/single_image_material_mlp/paco/{m}"
    for kd in sorted(p for p in od.iterdir() if p.is_dir()):
        nd = T2 / f"results/paco_material/{m}/mlp/{kd.name}"
        if not nd.is_dir():
            continue
        diffs = []
        for sd in sorted(p for p in kd.iterdir() if p.is_dir()):
            a = pd.read_csv(sd / "metrics.csv")
            b = pd.read_csv(nd / sd.name / "metrics.csv")
            a = a[a["group"] == "all"].set_index("test_kind")["bacc"]
            b = b[b["group"] == "all"].set_index("test_kind")["bacc"]
            diffs += list((a - b.reindex(a.index)).abs().values)
        mx = float(max(diffs)) if diffs else float("nan")
        out["checks"].append({"what": f"mlp R4 @ {kd.name} (all splits)", "n": len(diffs), "max_abs_diff": mx,
                              "ok": bool(diffs) and mx <= TOL_EXACT})
    return out


def main():
    task, m = sys.argv[1], sys.argv[2]
    res = mass(m) if task == "mass" else paco(m)
    res["ok"] = all(c["ok"] for c in res["checks"]) and len(res["checks"]) >= 4
    d = T2 / ("results/abo_mass" if task == "mass" else "results/paco_material") / m
    (d / "anchor.json").write_text(json.dumps(res, indent=1))
    for f in ("ANCHOR_OK", "ANCHOR_FAIL"):
        (d / f).unlink(missing_ok=True)
    (d / ("ANCHOR_OK" if res["ok"] else "ANCHOR_FAIL")).write_text(json.dumps(res["checks"], indent=0)[:4000])
    for c in res["checks"]:
        print(("OK  " if c["ok"] else "FAIL"), c["what"], {k: v for k, v in c.items() if k not in ("what", "ok", "keys")})
    print("ANCHOR", "OK" if res["ok"] else "FAIL", task, m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
