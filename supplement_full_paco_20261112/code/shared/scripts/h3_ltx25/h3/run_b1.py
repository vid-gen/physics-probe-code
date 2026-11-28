#!/usr/bin/env python
"""B1 (single-frame mass136 + ABO/PACO material) driver for minimax_h3 = the v2_fair 00_extract pipeline, unchanged.

The model is found by the v2_fair registry (models/minimax_h3.py).  This wrapper only adds what 00_extract lacks for a
33 B model: one model load for many ``--part k/n`` slices, a pid file and SIGTERM handling between parts (each part
is written atomically and is idempotent: ``<key>/_parts/pXXXofNNN.npz.done``; keys merge when all parts are done).
Everything per part (task table, DataLoader letterbox, sigma/seed loop, pooling, accumulators, write_part,
merge_parts, meta) is ``scripts/v2_fair/00_extract.run_task`` itself.

Usage (in env v2f_diffusion, from $PROBE_REPO):
  PYTHONPATH=src python scripts/h3_ltx25/h3/run_b1.py --task mass136 abo_material paco_material --parts 16 --worker 0/2
  # CPU structure test:
  PYTHONPATH=src:scripts/h3_ltx25/h3 python scripts/h3_ltx25/h3/run_b1.py --model h3_tiny_models:minimax_h3_tiny \
      --task mass136 --limit 4 --parts 2 --device cpu --out-root features/v2_fair_smoke/minimax_h3/_cputest
Output: features/v2_fair/<task>/minimax_h3/<key>/ (+ protocol.json in features/v2_fair/<task>/minimax_h3/).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))

import h3_core as H


def load_00():
    spec = importlib.util.spec_from_file_location("v2f_00_extract", REPO / "scripts/v2_fair/00_extract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="minimax_h3")
    ap.add_argument("--task", nargs="+", required=True)
    ap.add_argument("--parts", type=int, default=16, help="total parts per task (fixed for a run; = 00_extract --part */N)")
    ap.add_argument("--worker", default="0/1", help="i/n: this process does parts k with k %% n == i")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--positions", nargs="*", default=None)
    ap.add_argument("--keep-parts", action="store_true")
    ap.add_argument("--progress-every", type=int, default=20)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.num_workers > 4:
        raise SystemExit("num_workers <= 4")
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        import tempfile

        tempfile.tempdir = "/dev/shm"
    S00 = load_00()
    C = S00.C
    if args.out_root is None:
        args.out_root = str(C.SMOKE_FEATURE_ROOT if args.limit else C.FEATURE_ROOT)
    wi, wn = (int(v) for v in args.worker.split("/"))
    tasks = list(C.TASKS) if "all" in args.task else args.task
    spec, mod = S00._resolve_model(args.model)
    pidf = H.pid_file(f"b1_{spec.name}_w{wi}of{wn}")
    stop = H.StopFlag()
    meta_common = {
        "protocol_version": C.PROTOCOL_VERSION, "spec": spec.to_meta(), "precision": spec.precision,
        "weights_dir": spec.weights_dir, "env": os.environ.get("CONDA_DEFAULT_ENV", spec.env),
        "versions": S00._versions(), "code_sha256": {**S00._code_sha(mod), **H.code_sha([HERE / "h3_core.py", __file__])},
        "command": " ".join(sys.argv), "pooling_rule_version": "v2_fair-1",
        "driver": "scripts/h3_ltx25/h3/run_b1.py (00_extract.run_task per part)",
    }
    extractor = None
    reports = []
    t_start = time.time()
    try:
        for task in tasks:
            if task not in spec.extra.get("tasks", C.TASKS):
                print(f"[b1] skip {task} (not in spec tasks)", flush=True)
                continue
            proto = H.base_protocol(
                f"v2_fair/{task}", {"T": 1, "padding": "none (T=1 key-frame path)", "latent_frames": 1,
                                   "side": spec.side_for(task)},
                spec.sigmas_for(task), [int(p[1:]) - 1 for p in spec.positions],
                extra={"positions": list(spec.positions), "store": "v2_fair 00_extract stores (features.npz/index/meta)",
                       "batch_size": args.batch_size or spec.batch_for(task), "parts": args.parts},
                tiny=bool(spec.extra.get("tiny")))
            H.write_protocol_json(Path(args.out_root) / task / spec.name / "protocol.json", proto)
            for k in range(args.parts):
                if k % wn != wi:
                    continue
                if stop.requested:
                    break
                ns = argparse.Namespace(**vars(args))
                ns.part = (k, args.parts)
                keys = [C.key_name(p, s) for s in spec.sigmas_for(task) for p in spec.positions
                        if not args.positions or p in args.positions]
                done = all(C.key_done(args.out_root, task, spec.name, kk)
                           or Path(str(C.part_path(args.out_root, task, spec.name, kk, k, args.parts)) + ".done").exists()
                           for kk in keys)
                if extractor is None and not done:
                    t0 = time.time()
                    extractor = mod.build(spec, args.device)
                    print(f"[b1] built {spec.name} on {args.device} in {time.time() - t0:.1f}s", flush=True)
                    meta_common["backbone"] = extractor.describe()
                reports.append(S00.run_task(spec, mod, extractor, task, ns, meta_common))
            if stop.requested:
                print(f"[b1] stop requested (signal {stop.signal}); exiting after the current part", flush=True)
                break
    finally:
        if pidf.exists():
            pidf.unlink()
    if args.report:
        C.atomic_write_text(Path(args.report), json.dumps(reports, indent=1, default=str))
    print(json.dumps([{k: v for k, v in r.items() if k != "keys"} for r in reports], indent=1, default=str)[:4000])
    print(f"[b1] END wall={time.time() - t_start:.0f}s stopped={stop.requested}", flush=True)
    return 143 if stop.requested else 0


if __name__ == "__main__":
    raise SystemExit(main())
