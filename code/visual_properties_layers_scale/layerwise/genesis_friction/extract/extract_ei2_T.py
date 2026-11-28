#!/usr/bin/env python
"""Genesis driver for image encoders: full per-frame features for one image-encoder row, idempotent + pausable.
One forward pass writes two groups: <g0> (default e0: ordered) and <g12> (default e12: static/terminal/shuffle/reverse).
usage: python -I extract_ei2_T.py --model dinov3_vits16 [--limit N] [--g0 e0 --g12 e12]
pid: logs/genesis/pids/<prefix>_<row>.pid; on SIGTERM/SIGINT finish the current episode, then exit."""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.environ.get("GENESIS_CODE", ""), "first_round_pipeline/scripts/genesis/image_encoders"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import istore as tstore
sys.path.append(os.environ.get("VGGT_SRC", ""))
import ei2_core as C

import dataclasses as _dc
_orig_get_spec = C.get_spec


def _all_layer_spec(model):
    spec = _orig_get_spec(model)
    if model.startswith("dinov3"):
        from mass_probe.v2_fair.common import layer_key
        L = int(spec.extra["num_layers"])
        return _dc.replace(spec, positions=tuple(layer_key(l) for l in range(1, L + 1)))
    if model == "vggt_1b":
        from mass_probe.v2_fair import registry
        V = registry.module_of(model)
        names = ("enc",) + tuple(f"L{k}" for k in range(1, 25))
        V.VGGT_POSITIONS = names
        V.VGGT_AGG_LAYER_INDEX = {f"L{k}": k - 1 for k in range(1, 25)}
        V.VGGT_DIMS = dict({"enc": 1024}, **{f"L{k}": 2048 for k in range(1, 25)})
        return _dc.replace(spec, positions=names)
    raise SystemExit(f"all-layer patch: no recipe for {model}")


C.get_spec = _all_layer_spec
import torch

torch.set_num_threads(4)
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

WM = Path(os.path.join(os.environ.get("PROBE_REPO", ""), "env_setup/weights_manifest_genesis_image_encoders.json"))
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
