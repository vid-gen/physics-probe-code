"""Smoke comparison: orig4 split from the all-layer extraction (4 candidate layers, original rule) must equal, bit for bit, the frozen script
+ old 4-layer adapter without patches (--fallback none); fbmax_all may differ from the original rule only on fallback rows;
candidate-layer metadata of fbmax4 / fbmaxlast must be correct."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
root, m = Path(sys.argv[1]), sys.argv[2]
T = "paco_material"
res = {}
for kd in sorted((root / "none" / T / m).iterdir()):
    k = kd.name
    a = dict(np.load(kd / "features.npz")); o = dict(np.load(root / "feat/orig4" / T / m / k / "features.npz"))
    f = dict(np.load(root / "feat/fbmax_all" / T / m / k / "features.npz"))
    fi = pd.read_parquet(root / "feat/fbmax_all" / T / m / k / "index.parquet")
    eq = {n: bool(np.array_equal(a[n], o[n])) for n in a}
    fbm = fi["used_fallback"].to_numpy(bool)
    diffrows = np.flatnonzero(np.any(f["meanpool"] != o["meanpool"], axis=1))
    m4 = json.loads((root / "feat/fbmax4" / T / m / k / "meta.json").read_text())
    res[k] = {"orig4_equals_frozen_all_arrays": all(eq.values()), "per_array": eq, "n_rows": int(len(fbm)),
              "n_used_fallback": int(fbm.sum()), "rows_changed_in_fbmax": int(diffrows.size),
              "changed_subset_of_fallback": bool(set(diffrows) <= set(np.flatnonzero(fbm))),
              "valid_orig": int(o["valid"].sum()), "valid_fbmax": int(f["valid"].sum()),
              "fb_rows_finite": bool(np.isfinite(f["meanpool"][fbm]).all()), "fbmax4_candidate_keys": m4["candidate_keys"]}
allk = sorted(p.name for p in (root / "feat/fbmax_all" / T / m).iterdir())
lastd = sorted(p.name for p in (root / "feat/fbmaxlast" / T / m).iterdir())
ml = json.loads((root / "feat/fbmaxlast" / T / m / lastd[0] / "meta.json").read_text())
ok = all(r["orig4_equals_frozen_all_arrays"] and r["changed_subset_of_fallback"] and r["fb_rows_finite"] for r in res.values())
print(json.dumps({"PASS": ok, "n_all_layers": len(allk), "last_store": lastd, "last_candidate_keys": ml["candidate_keys"], **res}, indent=1))
