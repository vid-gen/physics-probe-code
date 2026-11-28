"""usage: python run_frozen.py <frozen script> [args...]
Patch readout.config.MATERIAL_CANON_INDEX in-process to the read-only canonical instance-index copy , then run the frozen script unchanged as __main__.
The canonical copies are read from $CANON_ROOT/features/material_pair/{abo,paco}/vitl16/index.parquet
(default CANON_ROOT = $DATA_ROOT/canon)."""
import os, runpy, sys
from pathlib import Path
ROOT = Path(os.environ["DATA_ROOT"])
C = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
CANON_ROOT = Path(os.environ.get("CANON_ROOT", str(ROOT / "canon")))
CANON = {ds: CANON_ROOT / f"features/material_pair/{ds}/vitl16/index.parquet" for ds in ("abo", "paco")}
import mass_probe.v2_fair.readout.config as CFG
for ds, p in CANON.items():
    CFG.MATERIAL_CANON_INDEX[ds] = str(p)
if os.environ.get("A_ALLOW_PARTIAL"):
    from mass_probe.v2_fair.readout import stores as _ST
    _orig_open = _ST.MaterialStore.open.__func__

    def _open(cls, model, ds, model_dir, canon_index, allow_partial=False, min_hard=None):
        return _orig_open(cls, model, ds, model_dir, canon_index, allow_partial=True, min_hard=min_hard)

    _ST.MaterialStore.open = classmethod(_open)
from mass_probe.v2_fair.readout import save_heads
save_heads.install_from_env()
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
