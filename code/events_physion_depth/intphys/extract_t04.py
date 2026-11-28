#!/usr/bin/env python3
"""Run the FROZEN IntPhys frame extractor frame-extractor (probe_repo/scripts/intphys/frame-extractor/run_row.py) unchanged.

release copy of release_geometry_seg/code/r2_intphys/extract_t04.py (2026-11-05). Only difference vs the frozen command
(`python frame-extractor/run_row.py --row <row> --shard k/n --group main`): the module-level ROOT (used only for
PROJECT_ROOT/features/intphys/<row>/<group>) and LOGS are re-bound so features land in
OUTPUT_ROOT/features/intphys2/<out_row>/main and logs in OUTPUT_ROOT/C/logs/intphys. Inputs (manifest, 65-frame cache), model
construction (frame_io.ImageEncoder -> image-encoder extractor ei2_core -> v2_fair registry), candidate layers, 32 frames
(cache indices 0,2,..,62), pooling and protocol hash are untouched.

--random-init (random-init control): patch the model loader (C/randinit.py) before building; output row dir gets suffix _randinit
and meta gets a 'random_init' field (not part of the protocol hash, so the readout protocol is identical).

usage: extract_t04.py --row dinov3_vitl16_frame [--random-init] [--shard k/n] [--debug-only]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

T = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
CO = Path(os.environ.get("PROBE_REPO", "probe_repo"))
T04 = Path(__file__).resolve().parent / "extractors/frame_extractor"
FEAT = T / "features/intphys2"
VGGT_SRC = Path(os.environ.get("VGGT_SRC", "third_party/vggt_a288dd0"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--debug-only", action="store_true", help="the 60 IntPhys2 Debug clips (go to the same main/)")
    ap.add_argument("--clips")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list-clips", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    out_row = a.row + ("_randinit" if a.random_init else "")
    froot = T / "C/froot" / ("rand" if a.random_init else "pre")
    (froot / "features/intphys").mkdir(parents=True, exist_ok=True)
    (FEAT / out_row).mkdir(parents=True, exist_ok=True)
    link = froot / "features/intphys" / a.row
    if not link.is_symlink():
        link.symlink_to(FEAT / out_row)
    assert Path(os.readlink(link)) == FEAT / out_row, (link, os.readlink(link))
    sys.dont_write_bytecode = True
    if str(VGGT_SRC) not in sys.path:
        sys.path.append(str(VGGT_SRC))
    os.chdir(CO)
    mod = load_module(T04 / "run_row.py", "intphys_T04_run_row")
    assert mod.ROOT == ROOT
    mod.ROOT = froot
    mod.LOGS = T / "C/logs/intphys" / out_row
    if a.random_init:
        sys.path.insert(0, str(CO / "src"))
        sys.path.insert(0, str(T / "C"))
        import randinit
        model = a.row.removesuffix("_frame")
        if model.startswith("dinov3_"):
            desc = randinit.patch_dinov3_hf()
        elif model == "vggt_1b":
            desc = randinit.patch_vggt()
        else:
            raise SystemExit(f"no random-init recipe for {a.row}")
        import mass_probe.intphys.frame_io as FIO
        real_build = FIO.build_encoder

        def build_encoder(row, device="cuda:0"):
            enc = real_build(row, device=device)
            enc.metadata["random_init"] = desc
            return enc
        FIO.build_encoder = build_encoder
    argv = ["--row", a.row, "--shard", a.shard, "--group", "debug" if a.debug_only else "main"]
    if a.debug_only:
        argv.append("--debug-only")
    if a.clips:
        argv += ["--clips", a.clips]
    if a.limit:
        argv += ["--limit", str(a.limit)]
    if a.list_clips:
        argv.append("--list-clips")
    sys.argv = ["run_row.py"] + argv
    return mod.main()


if __name__ == "__main__":
    raise SystemExit(main())
