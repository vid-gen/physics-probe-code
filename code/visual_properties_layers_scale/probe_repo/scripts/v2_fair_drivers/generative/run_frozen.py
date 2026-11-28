"""usage: python run_frozen.py <frozen script path> [original script args...]
In this process, first apply w3_paths.patch_v2f_canon() (material canonical instance tables re-pointed to the canon copy, sha256-checked), then run the frozen script unchanged as __main__
(e_r_run_readout.py / e_s_readout_spins.py / make_tables_v2.py) with arguments passed through. No existing file is modified."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w3_paths as WP

WP.patch_v2f_canon()
from mass_probe.v2_fair.readout import save_heads

save_heads.install_from_env()
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
