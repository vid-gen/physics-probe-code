#!/usr/bin/env python
"""Protocol-v2 readout entry point (mass: ridge; material: R3 -> select key -> R0/R1/R3), idempotent per model.

  --layout v2 (default): features/v2_fair/{mass136,abo_material,paco_material}/<model>/
  --layout v1          : features/abo_mass136/<model>/, features/material_pair/<ds>/<model>/ (for v1 regression checks)
  --mode v2 (default)  : material uses the global drop set (--union); --mode v1: the v1 vitl16 drop set (only to reproduce v1 numbers)

Usage (single local GPU):
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src MASS_PROBE_ROOT=$DATA_ROOT \
    python scripts/v2_fair/e_r_run_readout.py --tasks mass,abo,paco --models all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mass_probe.v2_fair.paper_models import PROPERTY_MODELS, V1_PROPERTY_MODELS
from mass_probe.v2_fair.readout import material as MT
from mass_probe.v2_fair.readout.config import FEATURES_V2, INVALID_UNION_PATH, RESULTS_V2, V2_TASK_DIRS
from mass_probe.v2_fair.readout.invalid_union import load_drop_keys
from mass_probe.v2_fair.readout.mass import build_mass_context
from mass_probe.v2_fair.readout.pipeline import run_mass_model, run_material_model


def model_dir(layout: str, features_root: Path, task: str, model: str) -> Path:
    if layout == "v1":
        return REPO / ("features/abo_mass136" if task == "mass" else f"features/material_pair/{task}") / model
    return features_root / V2_TASK_DIRS[task] / model


def discover(layout: str, features_root: Path, task: str):
    base = model_dir(layout, features_root, task, "_").parent
    if not base.is_dir():
        return []
    names = V1_PROPERTY_MODELS if layout == "v1" else PROPERTY_MODELS
    return sorted(p.name for p in base.iterdir() if p.name in names and p.is_dir())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="mass,abo,paco")
    ap.add_argument("--models", default="all")
    ap.add_argument("--layout", choices=("v1", "v2"), default="v2")
    ap.add_argument("--mode", choices=("v1", "v2"), default="v2")
    ap.add_argument("--features-root", default=str(FEATURES_V2))
    ap.add_argument("--union", default=str(INVALID_UNION_PATH))
    ap.add_argument("--out-root", default=str(RESULTS_V2))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--loco-selected-only", action="store_true", help="leave-one-category-out: run only the selected key (default: run all candidate keys, for the heat-map table)")
    ap.add_argument("--final-readouts", default="R3,R1,R0")
    ap.add_argument("--min-hard", type=int, default=None,
                    help="material validity threshold n_hard>=k (default None = the store valid column = >=1; the sensitivity table uses 4, together with the valid4 drop set passed via --union)")
    ap.add_argument("--log", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = Path(args.log) if args.log else out_root / "readout_log.txt"

    def emit(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    feats = Path(args.features_root)
    emit(f"start tasks={args.tasks} models={args.models} layout={args.layout} mode={args.mode} out={out_root}")
    for task in args.tasks.split(","):
        models = discover(args.layout, feats, task) if args.models == "all" else args.models.split(",")
        if task == "mass":
            ctx = build_mass_context()
            for m in models:
                d = model_dir(args.layout, feats, task, m)
                if not d.is_dir():
                    emit(f"[mass {m}] no store directory {d}, skipped")
                    continue
                try:
                    run_mass_model(m, d, out_root, ctx, device=args.device, loco_all_keys=not args.loco_selected_only,
                                   emit=emit, force=args.force)
                except FileNotFoundError as e:
                    emit(f"[mass {m}] skipped: {e}")
        else:
            drop, head = None, None
            if args.mode == "v2":
                drop, head = load_drop_keys(Path(args.union), task)
                if int(head.get("min_hard") or 1) != int(args.min_hard or 1):
                    raise SystemExit(f"--min-hard {args.min_hard} does not match min_hard={head.get('min_hard')} of the drop-set file")
                emit(f"[{task}] global drop set status={head.get('status')} n={head.get('n_union')} sha={head['sha256'][:12]} "
                     f"min_hard={head.get('min_hard')} sources={len(head.get('sources', []))}")
            ctx = MT.build_material_context(task, mode=args.mode, drop_keys=drop)
            emit(f"[{task}] pair context mode={args.mode} drop={ctx.drop_desc.get('n_drop_instances')} instances; "
                 + ", ".join(f"{s}: train/val {sd.train.y.size}/{sd.val.y.size}" for s, sd in ctx.splits.items()))
            for m in models:
                d = model_dir(args.layout, feats, task, m)
                if not d.is_dir():
                    emit(f"[{task} {m}] no store directory {d}, skipped")
                    continue
                try:
                    run_material_model(m, task, d, out_root, ctx, device=args.device, drop_keys=drop, emit=emit,
                                       force=args.force, final_readouts=tuple(args.final_readouts.split(",")),
                                       union_head=head, min_hard=args.min_hard)
                except FileNotFoundError as e:
                    emit(f"[{task} {m}] skipped: {e}")
    emit("all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
