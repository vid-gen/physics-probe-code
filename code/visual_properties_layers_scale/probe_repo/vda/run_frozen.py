"""usage: python run_frozen.py <frozen script path> [original script args...]
In-process: material canonical instance tables re-pointed to $CANON_ROOT (sha256-checked) -> readout-head side channel
save_heads.install_from_env() (enabled when V2F_SAVE_HEADS=<dir>; only records fitted heads, does not change the numeric path)
-> run the frozen script unchanged as __main__. Copied from the generative-model run_frozen.py, only the path module differs."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vda_paths as RP

RP.patch_v2f_canon()
from mass_probe.v2_fair.readout import save_heads

save_heads.install_from_env()
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
