"""Readout half of the zero-hard-token fallback switch (full-PACO re-run, LTX-2.5).

install() is a no-op unless env LTX_ZERO_HARD_FALLBACK=max_cover.  When on, it wraps the frozen
mass_probe.v2_fair.readout.stores.MaterialStore.open in-process (no file changed):
  valid_new = valid_store | (n_hard == 0 & occ_sum > 0)        (per key, AND over keys, same alignment as the original)
and refuses to run unless every key's meta.json says the vectors were pooled with the max_cover fallback
(spec.extra.material_zero_hard_fallback == "max_cover").  Rows with occ_sum == 0 stay invalid (they are reported).
Optional env LTX_FB_REPORT=<dir>: writes fallback_rows_<ds>.parquet / fallback_summary_<ds>.json there.
With the switch off the frozen readout runs untouched (store valid column = original rule n_hard >= 1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def install() -> bool:
    mode = os.environ.get("LTX_ZERO_HARD_FALLBACK", "")
    if not mode:
        print("[fbpatch] fallback OFF (frozen readout, store valid column)", flush=True)
        return False
    if mode != "max_cover":
        raise SystemExit(f"[fbpatch] unknown LTX_ZERO_HARD_FALLBACK={mode!r}")
    import pandas as pd
    from mass_probe.v2_fair.readout import stores as ST

    if getattr(ST.MaterialStore, "_full_paco_fb", False):
        return True
    orig = ST.MaterialStore.open.__func__

    def _open(cls, model, ds, model_dir, canon_index, allow_partial=False, min_hard=None):
        obj = orig(cls, model, ds, model_dir, canon_index, allow_partial=allow_partial, min_hard=min_hard)
        if min_hard is not None:
            raise SystemExit("[fbpatch] min_hard sensitivity readout is not defined with the fallback")
        if obj.layout != "v2":
            raise SystemExit("[fbpatch] v2 layout required")
        n = obj.n_canon
        valid = np.ones(n, dtype=bool)
        fb_any = np.zeros(n, dtype=bool)
        zero_any = np.zeros(n, dtype=bool)
        for k in obj.keys:
            f, perm, _rep = obj._where[k]
            meta = json.loads((Path(f).parent / "meta.json").read_text(encoding="utf-8"))
            ex = ((meta.get("spec") or {}).get("extra") or {})
            if ex.get("material_zero_hard_fallback") != "max_cover":
                raise SystemExit(f"[fbpatch] {f}: store was not extracted with the max_cover fallback")
            z = np.load(f, allow_pickle=False)
            v0 = np.asarray(z["valid"], dtype=bool)
            nh = np.asarray(z["n_hard"]).astype(np.int64)
            osum = np.asarray(z["occ_sum"], dtype=np.float64)
            fb = (nh == 0) & (osum > 0)
            zero = (~v0) & (~fb)
            v = v0 | fb
            if perm is not None:
                cov = perm >= 0
                vv = np.ones(n, dtype=bool); vv[cov] = v[perm[cov]]; v = vv
                ff = np.zeros(n, dtype=bool); ff[cov] = fb[perm[cov]]; fb = ff
                zz = np.zeros(n, dtype=bool); zz[cov] = zero[perm[cov]]; zero = zz
            valid &= v
            fb_any |= fb
            zero_any |= zero
        n_old_invalid = int((~obj.valid).sum())
        obj.valid = valid
        info = {"rule": "max_cover", "n_canon": int(n), "n_invalid_store_rule": n_old_invalid,
                "n_fallback_rows": int(fb_any.sum()), "n_still_invalid": int((~valid).sum()),
                "n_zero_cover_or_load_error": int(zero_any.sum())}
        obj.meta["zero_hard_fallback"] = info
        print(f"[fbpatch] {ds}/{model}: {json.dumps(info)}", flush=True)
        rep = os.environ.get("LTX_FB_REPORT")
        if rep:
            rd = Path(rep); rd.mkdir(parents=True, exist_ok=True)
            kc = ST.instance_key_cols(ds)
            ck = canon_index[kc].reset_index(drop=True).copy()
            ck["fallback_used"] = fb_any
            ck["still_invalid"] = ~valid
            ck.to_parquet(rd / f"fallback_rows_{ds}.parquet", index=False)
            (rd / f"fallback_summary_{ds}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        return obj

    ST.MaterialStore.open = classmethod(_open)
    ST.MaterialStore._full_paco_fb = True
    print("[fbpatch] fallback ON (max_cover): MaterialStore.open wrapped in-process", flush=True)
    return True
