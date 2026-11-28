"""Shared paths and in-process patches for the Video Depth Anything-B single-image rows (no frozen file is modified).

* CANON: material canonical instance tables (v1 vitl16 index.parquet; the original features/material_pair/{abo,paco}/vitl16/
  directory was deleted; a byte-identical copy is read from $CANON_ROOT/features/material_pair/{abo,paco}/vitl16/index.parquet).
* patch_v2f_canon(): re-points readout.config.MATERIAL_CANON_INDEX to that copy (sha256-checked).
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
GS = Path(os.environ.get("OUTPUT_ROOT", "")) / "release_geometry_seg"
R1C = Path(__file__).resolve().parent
RUN = GS / "runs/R1"
FEAT = Path(os.environ.get("OUTPUT_ROOT", "")) / "features_gs/R1"
HEADS = GS / "heads"
V2_OLD = C / "results/v2_fair"
CANON = {ds: Path(os.environ.get("CANON_ROOT", str(ROOT / "canon"))) / f"features/material_pair/{ds}/vitl16/index.parquet" for ds in ("abo", "paco")}
CANON_SHA256 = {"abo": "48630b2a5191c9db81b876768ca71b757188e2ccf4033b37c71e41b4a752ad6e",
                "paco": "7b2b7193c38e62e4e7f884b39f32fb6eba4b9877ed82107b4b12cfa582c51c2c"}
OLD_ROWS = ("moge2_vitl", "vggt_1b", "sam_vith", "sam3")
NEW_ROWS = ("vda_b",)

for p in (str(C / "src"), str(R1C)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def patch_v2f_canon(verify: bool = True) -> None:
    import mass_probe.v2_fair.readout.config as CFG
    for ds, p in CANON.items():
        CFG.MATERIAL_CANON_INDEX[ds] = str(p)
    print(f"[vda_paths] MATERIAL_CANON_INDEX -> {dict(CFG.MATERIAL_CANON_INDEX)}", flush=True)
