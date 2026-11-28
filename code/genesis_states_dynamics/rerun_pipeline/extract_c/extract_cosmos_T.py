#!/usr/bin/env python
"""the pipeline S1 driver: Cosmos-Predict2.5-2B (post / pre) Genesis features, idempotent + pausable (plan §7 decision).

  e0  : --group e0  --modes ordered                         --sigmas all       (5 sigma x 28 blocks)
  e12 : --group e12 --modes static,terminal,shuffle,reverse --sigmas selected  (selected_sigma.json, per task)
Layout native (decision): 33 / 17 source frames (data.native_indices). Each episode -> one npz via store.save_episode
(.tmp + os.replace, read-back check). Skips episodes with store.is_done (episode_id / video_sha / protocol_sha / keys).
SIGTERM/SIGINT -> finish current episode, exit 0. pid -> logs/genesis/pids/the pipeline_<task>.pid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MASS_PROBE_ROOT", (os.environ.get('DATA_ROOT', '<DATA_ROOT>') + ""))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, (os.environ.get('CODE_ROOT', '<CODE_ROOT>') + "/first_round_pipeline/src"))
sys.path.insert(0, (os.environ.get('CODE_ROOT', '<CODE_ROOT>') + '/first_round_pipeline/scripts/genesis/cosmos'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tstore

import numpy as np
import torch

torch.set_num_threads(4)
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S
from genesis_cosmos_core import LAYER_NAMES, CosmosGenesisExtractor, code_sha, encode_clip

MANIFEST_W = (os.environ.get('MODEL_ROOT', '<MODEL_ROOT>') + "/weights_manifests/weights_manifest_genesis_cosmos.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cosmos25_2b", "cosmos25_2b_pre", "cosmos25_2b_act", "cosmos25_2b_policy"])
    ap.add_argument("--group", default="e0")
    ap.add_argument("--modes", default="ordered")
    ap.add_argument("--sigmas", default="all", help="'all' | 'selected' | comma list of t-keys")
    ap.add_argument("--layout", default="native", choices=["native", "padfirst"])
    ap.add_argument("--task-name", default=None, help="pid/log task name (default <model>_<group>)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--mem-frac", type=float, default=0)
    args = ap.parse_args()
    modes = args.modes.split(",")
    tname = args.task_name or f"{args.model}_{args.group}"
    stop = S.StopFlag()
    S.write_pid("cosmos", tname + "_" + args.shard.replace("/", "of"))

    if args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    ext = CosmosGenesisExtractor(args.model, device="cuda:0")
    ckpt = ext.spec.ckpt
    wm = json.load(open(MANIFEST_W))["files"][ckpt]
    assert os.path.getsize(Path(ext.weights_dir) / ckpt) == wm["size"]
    if args.sigmas == "all":
        sig_desc = list(S.SIGMA_GRID)
    elif args.sigmas == "selected":
        sel_path = S.SELECTED_SIGMA
        sig_desc = {"source": str(sel_path), "sha256": D.file_sha(sel_path),
                    "per_task": json.loads(sel_path.read_text())[args.model]}
    else:
        sig_desc = args.sigmas.split(",")
    protocol = dict(
        model=args.model, executor="cosmos", plan="genesis_plan_v1.0 §2.3 / §7",
        checkpoint=str(Path(ext.weights_dir) / ckpt), checkpoint_sha256=wm["sha256"],
        layout=args.layout, size=D.SIZE, modes=modes, sigma_keys=sig_desc, noise_seeds=list(S.NOISE_SEEDS),
        noise="frame-sequential K=4 CPU generators (= wan/cosmos video extractors); sigma=0 single forward",
        layers=LAYER_NAMES, layer_note="blocks.i = transformer_blocks[i] output (before norm_out) = previous-round L{i+1}",
        dtype="DiT bf16 weights + bf16 autocast; VAE fp32; pooling fp32; stored fp32",
        input="(x-0.5)/0.5 in [-1,1]; Text2World (all latent frames noised, cond/pad mask 0, fps None); timestep=sigma; "
              "cr1 empty-prompt embedding; no CFG",
        time_groups="wan: latent0<-[0], latent f<-[4f-3..4f]", delta_split="wan: latents 1..K/2 vs K/2+1..K (latent0 excluded)",
        pooling="mass_probe.genesis.pool.pool_tokens (target / global / delta)", code_sha=code_sha(),
    )
    psha = S.write_protocol(args.model, protocol, group=args.group)
    rows = tstore.shard_rows(D.load_manifest(), args.shard)
    if args.limit:
        rows = rows[: args.limit]
    keys = [f"{mo}_{p}" for mo in modes for p in ("target", "global", "delta")]
    done0, total = S.progress(args.model, rows, args.group, psha, keys)
    print(f"[start] {time.strftime('%F %T')} model={args.model} group={args.group} modes={modes} done={done0}/{total} psha={psha[:12]}", flush=True)
    cache: dict = {}
    t_start, n_new = time.time(), 0
    for i, row in enumerate(rows):
        path = S.episode_path(args.model, row, args.group)
        if S.is_done(path, row, psha, keys):
            continue
        t0 = time.time()
        rgb, mask, vsha = D.load_visible(row)
        if args.sigmas == "all":
            skeys = list(S.SIGMA_GRID)
        elif args.sigmas == "selected":
            skeys = [sig_desc["per_task"][row["task"]]]
        else:
            skeys = sig_desc
        axis = S.make_axis(LAYER_NAMES, skeys)
        arrays = {}
        for mo in modes:
            idx = D.frame_indices(len(rgb), mo, args.layout)
            x, m = D.prepare(rgb, mask, idx)
            if mo in ("static", "terminal"):
                k = hashlib.sha256(x.numpy().tobytes() + m.numpy().tobytes() + ",".join(skeys).encode()).hexdigest()
                if k not in cache:
                    cache[k] = encode_clip(ext, x, m, skeys)[0]
                feats = cache[k]
            else:
                feats = encode_clip(ext, x, m, skeys)[0]
            arrays.update({f"{mo}_{p}": v for p, v in feats.items()})
            arrays[f"{mo}_source_indices"] = idx
        S.save_episode(path, row, arrays, psha, axis)
        if len(cache) > 64:
            cache.clear()
        n_new += 1
        if n_new % 20 == 1 or stop.requested:
            el = time.time() - t_start
            print(f"[{time.strftime('%F %T')}] {i + 1}/{total} new={n_new} last={time.time() - t0:.2f}s "
                  f"avg={el / n_new:.2f}s peakGB={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
        if stop.requested:
            print(f"[stop] signal {stop.signal}; exiting after episode {row['episode_id']}", flush=True)
            break
    done1, _ = S.progress(args.model, rows, args.group, psha, keys)
    print(f"[end] {time.strftime('%F %T')} done={done1}/{total} new={n_new} sec={time.time() - t_start:.0f}", flush=True)
    if done1 == total:
        print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
