"""Smoke comparison: the two stores <root>/none and <root>/max_cover (same batch of instances), compared key by key."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
cov = pd.read_parquet(sys.argv[2])
A = root / "none/paco_material/minimax_h3"
B = root / "max_cover/paco_material/minimax_h3"
keys = sorted(p.name for p in A.iterdir() if (p / "DONE").exists())
print("keys", len(keys))
ok_all = True
for k in keys:
    za, zb = np.load(A / k / "features.npz"), np.load(B / k / "features.npz")
    n = za["meanpool"].shape[0]
    c = cov.iloc[:n]
    assert list(za["sample_id"]) == c.sample_id.tolist()
    hard = za["n_hard"] >= 1
    fb = c.fallback_used.to_numpy()
    same_stats = all(np.array_equal(za[s], zb[s]) for s in ("valid", "n_hard", "occ_sum"))
    nh_cov = np.array_equal(za["n_hard"], c.n_hard.to_numpy())
    d_hard = float(np.abs(za["meanpool"][hard] - zb["meanpool"][hard]).max())
    d_mean = float(np.abs(za["mean"] - zb["mean"]).max())
    diff_fb = np.abs(za["meanpool"][fb] - zb["meanpool"][fb]).max(axis=1)
    multi = (c.n_maxcover.to_numpy()[fb] >= 1)
    nan = int(sum(np.isnan(zb[x]).sum() + np.isinf(zb[x]).sum() for x in ("meanpool", "mean")))
    ok = same_stats and nh_cov and d_hard == 0.0 and d_mean == 0.0 and nan == 0
    ok_all &= ok
    print(f"{k}: rows={n} hard={int(hard.sum())} fallback={int(fb.sum())} stats_equal={same_stats} n_hard==cover_info={nh_cov} "
          f"maxdiff(hard rows)={d_hard:.3g} maxdiff(image mean)={d_mean:.3g} fallback rows changed={int((diff_fb > 0).sum())}/{int(fb.sum())} nan/inf={nan}")
print("ALL_OK" if ok_all else "MISMATCH")
