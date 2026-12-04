#!/usr/bin/env python
"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, (os.environ.get('CODE_ROOT', '<CODE_ROOT>') + '/first_round_pipeline/scripts/genesis/imgenc'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tstore
sys.path.append((os.environ.get('OUTPUT_ROOT', '<OUTPUT_ROOT>') + '/baseline_rerun/B/third_party/vggt_src'))
import ei2_core as C
import torch

torch.set_num_threads(4)
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

WM = Path((os.environ.get('MODEL_ROOT', '<MODEL_ROOT>') + "/weights_manifests/weights_manifest_genesis_imgenc.json"))
E12 = ("static", "terminal", "shuffle", "reverse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--g0", default="e0")
    ap.add_argument("--g12", default="e12")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--random-init", action="store_true")
    args = ap.parse_args()
    model, row_model = args.model, C.row_name(args.model)
    if args.random_init:
        import randinit_C
        if model.startswith("dinov3"):
            randinit_C.patch_dinov3_hf()
        elif model == "vggt_1b":
            randinit_C.patch_vggt()
        else:
            raise SystemExit(f"no random-init recipe for {model}")
        row_model = row_model + "_randinit"
    stop = S.StopFlag()
    S.write_pid(C.EXECUTOR, row_model)
    wm = json.loads(WM.read_text())["models"].get(model)
    assert wm, "Missing model entry in weights manifest"
    weights = {p: v["sha256"] for p, v in wm["files"].items()}
    t_load = time.time()
    spec, ext = C.build(model, "cuda:0")
    print(f"[load] {time.time() - t_load:.0f}s resident {torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)
    axis = S.make_axis(list(spec.positions))
    sha0 = S.write_protocol(row_model, dict(C.protocol(model, spec, ext, args.g0, ["ordered"], weights), **({"random_init": randinit_C.DESCRIPTION} if args.random_init else {})), group=args.g0)
    sha12 = S.write_protocol(row_model, dict(C.protocol(model, spec, ext, args.g12, list(E12), weights), **({"random_init": randinit_C.DESCRIPTION} if args.random_init else {})), group=args.g12)
    rows = D.load_manifest()
    rows = tstore.shard_rows(rows, args.shard)
    if args.limit:
        rows = rows[: args.limit]
    k0 = [f"ordered_{p}" for p in C.POOLS]
    k12 = [f"{m}_{p}" for m in E12 for p in C.POOLS]
    d0, total = S.progress(row_model, rows, args.g0, sha0, k0)
    d12, _ = S.progress(row_model, rows, args.g12, sha12, k12)
    print(f"[start] {time.strftime('%F %T')} row={row_model} {args.g0}={d0}/{total} {args.g12}={d12}/{total}", flush=True)
    t_start, n_new = time.time(), 0
    for i, row in enumerate(rows):
        p0, p12 = S.episode_path(row_model, row, args.g0), S.episode_path(row_model, row, args.g12)
        need0, need12 = not S.is_done(p0, row, sha0, k0), not S.is_done(p12, row, sha12, k12)
        if not (need0 or need12):
            continue
        t0 = time.time()
        rgb, mask, _ = D.load_visible(row)
        feats = C.episode_features(ext, spec, rgb, mask)
        if need12:
            S.save_episode(p12, row, {k: v for k, v in feats.items() if k.split("_", 1)[0] in E12}, sha12, axis)
        if need0:
            S.save_episode(p0, row, {k: v for k, v in feats.items() if k.startswith("ordered_")}, sha0, axis)
        n_new += 1
        if n_new % 50 == 1 or stop.requested:
            el = time.time() - t_start
            print(f"[{time.strftime('%F %T')}] {i + 1}/{total} new={n_new} last={time.time() - t0:.2f}s avg={el / n_new:.2f}s "
                  f"peakGB={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
        if stop.requested:
            print(f"[stop] signal {stop.signal}; exiting after episode {row['episode_id']}", flush=True)
            break
    d0, _ = S.progress(row_model, rows, args.g0, sha0, k0)
    d12, _ = S.progress(row_model, rows, args.g12, sha12, k12)
    print(f"[end] {time.strftime('%F %T')} {args.g0}={d0}/{total} {args.g12}={d12}/{total} new={n_new} sec={time.time() - t_start:.0f}", flush=True)
    if d0 == total and d12 == total:
        print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
