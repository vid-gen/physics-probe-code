"""v2_fair read-out root = frozen rows ($PROBE_REPO/results/v2_fair, symlinks, read-only)
+ VAE rows from the earlier VAE-baseline run (work/results/v2_fair/<sub>/{sdvae_latent,sd35vae_latent}, symlinks) + real dirs for the WoW / Cosmos rows.
make_tables_v2.py on this root prints the frozen 23 + 2 VAE + 2 world-model rows (old numbers unchanged).
usage: python prepare_v2f_root.py <out_root>   (idempotent)"""
import os
import sys
from pathlib import Path

SRC = Path(os.path.join(os.environ.get("PROBE_REPO", ""), "results/v2_fair"))
W3R = Path(os.path.join(os.environ.get("DATA_ROOT", ""), "release_generative_models/runs/W3/work/results/v2_fair"))
NEW = {"wow_1p3b", "cosmos25_2b"}
out = Path(sys.argv[1])
n = 0
for sub in ("mass136", "material/abo", "material/paco", "valid4/material/abo", "valid4/material/paco"):
    (out / sub).mkdir(parents=True, exist_ok=True)
    srcs = [d for d in sorted((SRC / sub).iterdir()) if d.is_dir() and not d.name.startswith(("_", "."))]
    srcs += [W3R / sub / r for r in ("sdvae_latent", "sd35vae_latent") if (W3R / sub / r).is_dir()]
    for d in srcs:
        if d.name in NEW:
            raise SystemExit(f"unexpected existing {d}")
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
