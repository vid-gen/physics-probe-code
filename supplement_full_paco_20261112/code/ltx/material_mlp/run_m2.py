"""usage: python run_m2.py units --model M --ds paco --keys K1,K2   (env MM_FEAT, MM_OUT, MM_LOCKS_ROOT)
fbpatch.install() (no-op unless LTX_ZERO_HARD_FALLBACK=max_cover), then the m2_mlp.py copy unchanged as __main__."""
import os, runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import fbpatch
fbpatch.install()
sys.argv = [str(HERE / "m2_mlp.py")] + sys.argv[1:]
runpy.run_path(str(HERE / "m2_mlp.py"), run_name="__main__")
