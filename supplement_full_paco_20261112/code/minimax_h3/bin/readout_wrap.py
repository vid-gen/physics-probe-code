"""In-process wrapper of the frozen readout script (no existing file is changed):
  python readout_wrap.py [--naflex] [--valid-from <cover.parquet> --valid-col valid_fallback] [--dump-dir <dir>] \
         <frozen script> [original script args...]
  * canonical instance table: readout.config.MATERIAL_CANON_INDEX['paco'] is pointed at OUTPUT_ROOT/h3/canon/paco_vitl16_index.parquet
    (the original ${PROBE_REPO}/features/material_pair/paco/vitl16/index.parquet is not shipped; this file is the identical
    canonical instance index).
  * --naflex: old protocol (naflex_rule.py, unchanged): H3 does not enter the shared drop set; its own invalid instances
    are dropped additionally.
  * --valid-from: fallback protocol; after MaterialStore.open returns, valid is replaced by the cover_info valid_fallback
    column (first checks that cover_info n_hard equals store n_hard row by row). Without it = the store's original valid
    column (original rule n_hard>=1).
  * --dump-dir: records the instance list actually used by the readout and all pair lists (train/val/test).
  * with V2F_SAVE_HEADS=<dir> the readout heads are additionally saved (save_heads.install_from_env; numerics unchanged).
"""
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

RUN = Path(os.environ["OUTPUT_ROOT"])
REPO = Path(os.environ["PROBE_REPO"])
CANON = RUN / "h3/canon/paco_vitl16_index.parquet"
CANON_SHA = "7b2b7193c38e62e4e7f884b39f32fb6eba4b9877ed82107b4b12cfa582c51c2c"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, os.path.join(os.environ["PROBE_REPO"], "scripts/h3_ltx25/naflex"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))

argv = sys.argv[1:]


def pop_flag(name):
    if name in argv:
        argv.remove(name)
        return True
    return False


def pop_opt(name):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return None


naflex = pop_flag("--naflex")
valid_from = pop_opt("--valid-from")
valid_col = pop_opt("--valid-col") or "valid_fallback"
dump_dir = pop_opt("--dump-dir")
cand_keys = pop_opt("--candidate-keys")

import numpy as np
import pandas as pd

import mass_probe.v2_fair.readout.config as CFG

CFG.MATERIAL_CANON_INDEX["paco"] = str(CANON)
print(f"[readout_wrap] MATERIAL_CANON_INDEX[paco] -> {CANON}", flush=True)
if naflex:
    import naflex_rule

    naflex_rule.apply()

from mass_probe.v2_fair.readout import material as MT
from mass_probe.v2_fair.readout import pipeline as PL
from mass_probe.v2_fair.readout import stores as ST

if cand_keys:
    _ck = [k for k in cand_keys.split(",") if k]
    ST._restrict = lambda keys, cand, allow_partial: (list(keys), [])
    _orig_open0 = ST.MaterialStore.open.__func__

    def _open_ck(cls, model, ds, model_dir, canon_index, allow_partial=False, min_hard=None):
        obj = _orig_open0(cls, model, ds, model_dir, canon_index, allow_partial=allow_partial, min_hard=min_hard)
        miss = [k for k in _ck if k not in obj.keys]
        if miss:
            raise KeyError(f"--candidate-keys: {miss} not in store")
        obj.excluded_keys = list(obj.excluded_keys) + [k for k in obj.keys if k not in _ck]
        obj.keys = list(_ck)
        obj._where = {k: obj._where[k] for k in _ck}
        obj.meta["candidate_keys_restricted"] = list(_ck)
        print(f"[readout_wrap] {model}/{ds}: candidate keys restricted to {len(_ck)}: {_ck[:3]}...{_ck[-1]}", flush=True)
        return obj

    ST.MaterialStore.open = classmethod(_open_ck)
    PL.MaterialStore = ST.MaterialStore

if valid_from:
    cov = pd.read_parquet(valid_from)
    _orig_open = ST.MaterialStore.open.__func__

    def _open(cls, model, ds, model_dir, canon_index, allow_partial=False, min_hard=None):
        obj = _orig_open(cls, model, ds, model_dir, canon_index, allow_partial=allow_partial, min_hard=min_hard)
        if ds != "paco":
            return obj
        ci = canon_index[["image_id", "ann_id"]].reset_index(drop=True)
        m = ci.merge(cov[["image_id", "ann_id", "n_hard", valid_col, "fallback_used", "zero_cover"]],
                     on=["image_id", "ann_id"], how="left", validate="one_to_one")
        if m[valid_col].isna().any():
            raise RuntimeError("cover_info does not cover all canonical instances")
        if obj.n_hard is None or not np.array_equal(np.asarray(obj.n_hard, np.int64), m["n_hard"].to_numpy(np.int64)):
            raise RuntimeError("cover_info n_hard differs from store n_hard")
        old = obj.valid.copy()
        obj.valid = m[valid_col].to_numpy(bool)
        if (old & ~obj.valid).any():
            raise RuntimeError("fallback turned some valid instances invalid")
        obj.meta["valid_rule_er"] = obj.meta.get("valid_rule_er", "") + f"; fallback protocol: valid := cover_info.{valid_col}"
        print(f"[readout_wrap] {model}/{ds}: valid original rule {int(old.sum())} -> {valid_col} {int(obj.valid.sum())}"
              f" (fallback used {int((obj.valid & ~old).sum())}; zero coverage {int(m['zero_cover'].sum())})", flush=True)
        return obj

    ST.MaterialStore.open = classmethod(_open)
    PL.MaterialStore = ST.MaterialStore

_last_ctx = {}
_orig_build = MT.build_material_context


def _build(*a, **k):
    ctx = _orig_build(*a, **k)
    _last_ctx["ctx"] = ctx
    _last_ctx["drop"] = k.get("drop_keys")
    return ctx


MT.build_material_context = _build


from lists_common import dump_lists


if dump_dir:
    _orig_rmm = PL.run_material_model

    def _rmm(model, ds, *a, **k):
        r = _orig_rmm(model, ds, *a, **k)
        dump_lists(_last_ctx["ctx"], Path(dump_dir) / ds / model, drop_keys=_last_ctx.get("drop"))
        return r

    PL.run_material_model = _rmm

from mass_probe.v2_fair.readout import save_heads

save_heads.install_from_env()
script = argv[0]
sys.argv = argv
print(f"[readout_wrap] naflex={naflex} valid_from={valid_from} cand_keys={cand_keys} dump_dir={dump_dir} heads={os.environ.get('V2F_SAVE_HEADS')}",
      flush=True)
runpy.run_path(script, run_name="__main__")
