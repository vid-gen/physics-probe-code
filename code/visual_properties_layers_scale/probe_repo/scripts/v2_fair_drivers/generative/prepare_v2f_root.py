"""Link published frozen property results into the output tree before running WoW and Cosmos.

Usage: python prepare_v2f_root.py <out_root>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from mass_probe.v2_fair.paper_models import PROPERTY_MODELS

SRC = Path(os.path.join(os.environ.get("PROBE_REPO", ""), "results/v2_fair"))
NEW = {"wow_1p3b", "cosmos25_2b"}
out = Path(sys.argv[1])
n = 0
for sub in ("mass136", "material/abo", "material/paco", "valid4/material/abo", "valid4/material/paco"):
    (out / sub).mkdir(parents=True, exist_ok=True)
    source = SRC / sub
    directories = sorted(source.iterdir()) if source.is_dir() else []
    for d in directories:
        if d.name not in PROPERTY_MODELS or d.name in NEW or not d.is_dir():
            continue
        link = out / sub / d.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(d.resolve() if d.is_symlink() else d)
            n += 1
for name in ("attrib",):
    link = out / name
    if not link.exists() and not link.is_symlink():
        link.symlink_to(SRC / name)
        n += 1
print(f"[w5 prepare_v2f_root] {out}: new links {n}")
