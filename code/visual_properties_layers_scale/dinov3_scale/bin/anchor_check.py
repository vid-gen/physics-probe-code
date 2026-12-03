"""DINOv3 size series anchor gate (temporal_and_shape_controls).

usage: anchor_check.py <model>
  ridge (frozen v2_fair readout): new R/res/abo_mass/<m>/ridge/mass136/<m>/candidates.csv vs the previous store at the
    common keys (S/B/H+/7B: $PROBE_REPO/results/v2_fair/mass136/<m>/candidates.csv = 4 candidate layers;
    L: paper_runs_20261106_layerwise all 24 layers).  Columns val / in-domain test / LOCO, tolerance 0.01 (expected bitwise).
  L only: MLP in-domain at L21 (the layerwise round's val-selected MLP layer) vs that round, tolerance 0.03
    (batched GPU MLP; only dropout masks / summation order differ).
writes R/res/abo_mass/<m>/anchor.json and ANCHOR_OK or ANCHOR_FAIL; exit 0 when inputs exist.
"""
import os
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T4 = Path(os.environ.get("OUTPUT_ROOT", "")) / "temporal_and_shape_controls"
LW = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise/results/abo_mass"
V2F = Path(os.environ.get("PROBE_REPO", "")) / "results/v2_fair/mass136"
TOL_EXACT, TOL_MLP = 0.01, 0.03


def main(m):
    R = T4 / "R/res/abo_mass" / m
    out = {"task": "mass", "model": m, "checks": []}
    new = pd.read_csv(R / f"ridge/mass136/{m}/candidates.csv").set_index("key")
    oldp = (LW / m / f"ridge/mass136/{m}/candidates.csv") if m == "dinov3_vitl16" else (V2F / m / "candidates.csv")
    old = pd.read_csv(oldp).set_index("key")
    common = sorted(set(new.index) & set(old.index))
    out["old_source"] = str(oldp)
    for c in ("val_mae_log2", "report_in_domain_test_mae_log2", "report_loco_mae_log2"):
        d = (new.loc[common, c] - old.loc[common, c]).abs()
        out["checks"].append({"what": f"ridge {c}", "keys": common, "max_abs_diff": float(d.max()),
                              "ok": bool(d.max() <= TOL_EXACT)})
    if m == "dinov3_vitl16":
        k = "L21"
        new_m = json.loads((R / f"mlp/{k}/metrics.json").read_text())["in_domain_test"]["mae_log2"]
        old_m = json.loads((LW / m / f"mlp/{k}/metrics.json").read_text())["in_domain_test"]["mae_log2"]
        out["checks"].append({"what": f"mlp in_domain_test @ {k}", "new": new_m, "old": old_m,
                              "abs_diff": abs(new_m - old_m), "ok": bool(abs(new_m - old_m) <= TOL_MLP)})
    out["ok"] = all(c["ok"] for c in out["checks"]) and len(common) > 0
    (R / "anchor.json").write_text(json.dumps(out, indent=1))
    for f in ("ANCHOR_OK", "ANCHOR_FAIL"):
        (R / f).unlink(missing_ok=True)
    (R / ("ANCHOR_OK" if out["ok"] else "ANCHOR_FAIL")).write_text(json.dumps(out["checks"]))
    print(json.dumps(out["checks"]))
    print("ANCHOR", "OK" if out["ok"] else "FAIL", m)


if __name__ == "__main__":
    main(sys.argv[1])
