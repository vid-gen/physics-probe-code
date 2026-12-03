"""usage: python run_frozen_fb.py <frozen script> [args...]
= paper_runs_20261106_layerwise/H/bin/run_frozen.py (canon index -> read-only copy under CANON_ROOT; save_heads from env)
+ fbpatch.install() (no-op unless LTX_ZERO_HARD_FALLBACK=max_cover) + key-view restriction (LTX_KEY_VIEW=1).  Then runs the frozen script unchanged as __main__."""
import os, runpy, sys
from pathlib import Path
ROOT = Path(os.environ["DATA_ROOT"])
C = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(C / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
CANON_ROOT = Path(os.environ.get("CANON_ROOT", os.path.join(os.environ["DATA_ROOT"], "canon")))
CANON = {ds: CANON_ROOT / f"features/material_pair/{ds}/vitl16/index.parquet" for ds in ("abo", "paco")}
import mass_probe.v2_fair.readout.config as CFG
for ds, p in CANON.items():
    CFG.MATERIAL_CANON_INDEX[ds] = str(p)
import fbpatch
fbpatch.install()
if os.environ.get("LTX_KEY_VIEW"):
    from mass_probe.v2_fair.readout import stores as _ST

    def _restrict_view(keys, cand, allow_partial):
        if not cand:
            return keys, []
        cand = [str(k) for k in cand]
        extra = [k for k in keys if k not in cand]
        if extra:
            raise KeyError(f"view keys not in meta candidate_keys: {extra}")
        out = [k for k in cand if k in keys]
        print(f"[run_frozen_fb] key view: {len(out)} of {len(cand)} stored keys: {out[0]} .. {out[-1]}", flush=True)
        return out, []
    _ST._restrict = _restrict_view
from mass_probe.v2_fair.readout import save_heads
save_heads.install_from_env()
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
