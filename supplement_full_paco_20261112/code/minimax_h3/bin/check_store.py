"""MiniMax-H3 PACO feature store check.
  --precheck: every candidate key is either merged (DONE) or has all 16 shards .done (a later run_b1 then only merges and
              does not load the model); otherwise exit 3.
  default: all 20 keys DONE; 41249 rows, NaN/inf = 0; n_hard and cover info equal
           row by row; valid column = original rule (n_hard>=1 and image read OK), 31277 valid; fallback row count.
           Writes json, exits 1 on failure."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = [f"L{l}_s{s}" for s in ("0.000", "0.150", "0.255", "0.420") for l in range(1, 51)]
SHA = "5dec1f3648d12dc9a576c73c8961554d2470388ec07ad4c96d1a58524bab7d8e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help=".../v2_fair/paco_material/minimax_h3")
    ap.add_argument("--cover", required=True)
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--lw-only", action="store_true", help="precheck only the 180 keys of the 45 supplementary layers (the old 5 layers live in another directory)")
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", nargs="*", default=[], help="smoke stores (same first 400 instances, fallback switch): the first 80 images (first 10 full batches) must be bit-identical to the full run")
    a = ap.parse_args()
    S = Path(a.store)
    if a.precheck:
        bad = []
        for k in (KEYS if not a.lw_only else [k for k in KEYS if int(k.split("_")[0][1:]) % 10]):
            if (S / k / "DONE").exists():
                continue
            n = sum((S / k / "_parts" / f"p{i:03d}of{a.parts:03d}.npz.done").exists() for i in range(a.parts))
            if n != a.parts:
                bad.append(f"{k}:{n}/{a.parts}")
        print("precheck", "OK" if not bad else f"INCOMPLETE {bad}")
        sys.exit(3 if bad else 0)
    cov = pd.read_parquet(a.cover)
    res, ok = {}, True
    for k in KEYS:
        d = S / k
        r = {"done": (d / "DONE").exists()}
        if not r["done"]:
            res[k], ok = r, False
            continue
        meta = json.loads((d / "meta.json").read_text())
        z = np.load(d / "features.npz")
        nh, v = z["n_hard"], z["valid"]
        r.update({"n_rows": meta["n_rows"], "n_nan": meta["n_nan"],
                  "n_inf": meta["n_inf"], "n_valid": int(v.sum()), "n_load_errors": meta.get("n_load_errors"),
                  "sample_ids_equal_cover": list(z["sample_id"]) == cov.sample_id.tolist(),
                  "n_hard_equal_cover": bool(np.array_equal(nh, cov.n_hard.to_numpy())),
                  "valid_equal_strict": bool(np.array_equal(v, cov.valid_strict.to_numpy())),
                  "dim": int(z["meanpool"].shape[1]),
                  "zero_vec_rows": int((np.abs(z["meanpool"]).sum(1) == 0).sum())})
        r["ok"] = (r["n_rows"] == 41249 and r["n_nan"] == 0 and r["n_inf"] == 0 and r["n_valid"] == 31277 and r["dim"] == 5376
                   and r["sample_ids_equal_cover"] and r["n_hard_equal_cover"] and r["valid_equal_strict"])
        ok &= r["ok"]
        res[k] = r
        print(k, r, flush=True)
    smoke = None
    smoke = {}
    img = cov.image_id.to_numpy()
    first = list(dict.fromkeys(img.tolist()))[:80]
    rows = np.flatnonzero(np.isin(img, first))
    for sp in a.smoke:
        if not Path(sp).is_dir():
            continue
        dd = {}
        for k in KEYS:
            if not (Path(sp) / k / "DONE").exists():
                continue
            zs, zf = np.load(Path(sp) / k / "features.npz"), np.load(S / k / "features.npz")
            dd[k] = max(float(np.abs(zs[r][rows] - zf[r][rows]).max()) for r in ("meanpool", "mean"))
        smoke[sp] = {"n_rows_compared": int(rows.size), "n_keys": len(dd), "max_abs_diff": max(dd.values()) if dd else None,
                     "bitwise_equal": bool(dd) and all(v == 0.0 for v in dd.values())}
        print("smoke vs full:", sp, smoke[sp], flush=True)
    out = {"all_ok": ok, "smoke_vs_full": smoke, "n_fallback_rows": int(cov.fallback_used.sum()), "n_zero_cover": int(cov.zero_cover.sum()),
           "keys": res}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print("ALL_OK" if ok else "CHECK_FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
