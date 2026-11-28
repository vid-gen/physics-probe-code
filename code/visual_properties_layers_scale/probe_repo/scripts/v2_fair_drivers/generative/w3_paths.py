"""Shared paths and in-process patches for the generative-model drivers (no frozen file is modified).

* CANON: material canonical instance tables (v1 vitl16 index.parquet). Originally at $PROBE_REPO/features/material_pair/{abo,paco}/vitl16/;
  that directory was deleted together with features/; a byte-identical copy was extracted into the canon directory (same path layout),
  and used after check_canon.py verified that pair counts and pairs match the frozen results one by one.
* patch_v2f_canon(): re-points readout.config.MATERIAL_CANON_INDEX (material.py references the same dict object) to the canon copy.
* patch_genesis_roots(): re-points FEATURE_ROOT / RESULT_ROOT / LOG_DIR / PID_DIR / SELECTED_SIGMA of mass_probe.genesis.store
  and readout_bridge.RESULT_ROOT to the working directory (store/readout_bridge functions read module globals at call time, so the patch takes effect).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
W3 = ROOT / "release_generative_models/runs/W3"
WORK = Path(os.environ.get("W3_WORK", str(W3 / "work")))
CANON_ROOT = Path(os.environ.get("CANON_ROOT", str(ROOT / "canon")))
CANON = {ds: CANON_ROOT / f"features/material_pair/{ds}/vitl16/index.parquet" for ds in ("abo", "paco")}
CANON_SHA256 = {"abo": "48630b2a5191c9db81b876768ca71b757188e2ccf4033b37c71e41b4a752ad6e",
                "paco": "7b2b7193c38e62e4e7f884b39f32fb6eba4b9877ed82107b4b12cfa582c51c2c"}
VAE_ROWS = ("sdvae_latent", "sd35vae_latent")

if str(C / "src") not in sys.path:
    sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))


def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def patch_v2f_canon(verify: bool = True) -> None:
    import mass_probe.v2_fair.readout.config as CFG
    for ds, p in CANON.items():
        if not p.is_file():
            raise FileNotFoundError(f"canon {ds} not found at {p} (extract the canonical tables first)")
        CFG.MATERIAL_CANON_INDEX[ds] = str(p)
    print(f"[w3_paths] MATERIAL_CANON_INDEX -> {dict(CFG.MATERIAL_CANON_INDEX)}", flush=True)


def genesis_roots(work: Path = WORK):
    return dict(FEATURE_ROOT=work / "features/genesis", RESULT_ROOT=work / "results/genesis_probe",
                LOG_DIR=work / "logs/genesis")


def patch_genesis_roots(work: Path = WORK) -> dict:
    from mass_probe.genesis import store as S
    from mass_probe.genesis import readout_bridge as RB
    r = genesis_roots(work)
    for d in r.values():
        d.mkdir(parents=True, exist_ok=True)
    S.FEATURE_ROOT, S.RESULT_ROOT, S.LOG_DIR = r["FEATURE_ROOT"], r["RESULT_ROOT"], r["LOG_DIR"]
    S.PID_DIR = S.LOG_DIR / "pids"
    S.SELECTED_SIGMA = S.LOG_DIR / "selected_sigma.json"
    RB.RESULT_ROOT = S.RESULT_ROOT
    print(f"[w3_paths] genesis roots -> {r}", flush=True)
    return r
