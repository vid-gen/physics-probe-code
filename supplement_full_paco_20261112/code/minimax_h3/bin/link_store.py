"""Build the merged view: <all>/paco_material/minimax_h3/<key> -> the same-named key directory in the old 5-layer store
or the supplementary 45-layer store (symlink).
Both sides must be merged (DONE), non-overlapping, and total exactly 200 keys (50 layers x 4 levels). Idempotent.
usage: python link_store.py --old <STORE_OLD> --lw <STORE_LW> --all <STORE>"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True)
ap.add_argument("--lw", required=True)
ap.add_argument("--all", required=True)
a = ap.parse_args()
old = {p.name: p for p in Path(a.old).iterdir() if p.is_dir() and (p / "DONE").is_file()}
lw = {p.name: p for p in Path(a.lw).iterdir() if p.is_dir() and (p / "DONE").is_file()}
want = {f"L{l}_s{s}" for s in ("0.000", "0.150", "0.255", "0.420") for l in range(1, 51)}
ov = set(old) & set(lw)
if ov or set(old) | set(lw) != want or len(old) != 20:
    print(f"FAIL old={len(old)} lw={len(lw)} overlap={sorted(ov)[:3]} missing={sorted(want - set(old) - set(lw))[:5]}")
    sys.exit(1)
dst = Path(a.all)
dst.mkdir(parents=True, exist_ok=True)
for k, src in {**old, **lw}.items():
    l = dst / k
    if l.is_symlink() and Path(os.readlink(l)) == src.resolve():
        continue
    if l.exists() or l.is_symlink():
        l.unlink()
    l.symlink_to(src.resolve())
print(f"OK linked {len(old)} (old 5 layers) + {len(lw)} (supplementary 45 layers) = {len(old) + len(lw)} keys -> {dst}")
