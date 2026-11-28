"""MiniMax-H3 PACO extraction entry point: runs ${PROBE_REPO}/scripts/h3_ltx25/h3/run_b1.py (= 00_extract.run_task) unchanged,
doing only two things inside this process:
  1. --fallback {none,max_cover}: none = original function (bit-for-bit old behaviour); max_cover = the h3_fallback
     fallback (only changes the pooled vectors of n_hard==0 rows).
  2. the pid file is redirected to OUTPUT_ROOT/h3/pids/ (the original h3_core.pid_file writes into the old run directory
     diffusion_encoder/logs/h3_ltx25/pids, which is left untouched).
All other arguments are passed through to run_b1.py unchanged."""
import os
import runpy
import sys
from pathlib import Path

RUN = Path(os.environ["OUTPUT_ROOT"])
REPO = Path(os.environ["PROBE_REPO"])
H3DIR = REPO / "scripts/h3_ltx25/h3"
for p in (REPO / "src", H3DIR, Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))

argv = sys.argv[1:]
mode = "none"
if "--fallback" in argv:
    i = argv.index("--fallback")
    mode = argv[i + 1]
    del argv[i:i + 2]

import h3_core


def _pid_file(task: str) -> Path:
    d = RUN / "h3/pids"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"fullpaco_{task}_{os.getpid()}.pid"
    cmd = Path(f"/proc/{os.getpid()}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    p.write_text(f"{os.getpid()}\n{cmd}\n")
    return p


h3_core.pid_file = _pid_file
import h3_fallback

h3_fallback.install(mode)
script = str(H3DIR / "run_b1.py")
sys.argv = [script] + argv
print(f"[run_b1_fb] fallback={mode} argv={argv}", flush=True)
runpy.run_path(script, run_name="__main__")
