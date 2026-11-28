#!/usr/bin/env python3
"""Cache-only IntPhys video-generator-extractor extraction, resumable at clip boundaries.

release copy of probe_repo/scripts/intphys/video-generator-extractor/run_row.py (2026-11-05). Only changes: default
--output-root -> OUTPUT_ROOT/features/intphys2, pid dir -> OUTPUT_ROOT/C/logs/pids, video-generator-extractor dir added to sys.path (adapters and
gpu_temperature imported read-only from there). Numerics untouched."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
REPO = Path(os.environ.get('PROBE_REPO', 'probe_repo'))
os.environ.setdefault('MASS_PROBE_ROOT', str(ROOT))
for p in [REPO / 'src', REPO / 'scripts/genesis/ew', REPO / 'scripts/genesis/ev', REPO / 'scripts/genesis/E-C', REPO / 'scripts/intphys/T03']:
    sys.path.insert(0, str(p))
from gpu_temperature import temperature_guard

ROWS = {
    'wan21_1p3b': ('wan_adapter', 'spins_wan', 30, 1536),
    'wanvae_latent': ('wan_adapter', 'spins_wan', 1, 16),
    'wow_1p3b': ('wan_adapter', 'wow_probe', 30, 1536),
    'wow_1p3b_i2v': ('wan_adapter', 'wow_probe', 30, 1536),
    'cosmos25_2b': ('cosmos_adapter', 'cosmos_probe', 28, 2048),
    'cosmos25_2b_pre': ('cosmos_adapter', 'cosmos_probe', 28, 2048),
    'cosmos25_2b_act': ('cosmos_adapter', 'cosmos_probe', 28, 2048),
    'cosmos25_2b_policy': ('cosmos_adapter', 'cosmos_probe', 28, 2048),
    'cogvideox_2b': ('cog_adapter', 'cogvx_probe', 30, 1920),
    'wan21_14b': ('wan14_intphys_adapter', 'spins_wan', 40, 5120),
}
STOP = False


def stopping(signum, _frame):
    global STOP
    STOP = True
    print(f'SIGNAL {signum}: finish current clip then exit', flush=True)


def select(args):
    with args.manifest.open(newline='') as f:
        all_rows = list(csv.DictReader(f))
    if 'in_train' not in all_rows[0]:
        raise ValueError('manifest must explicitly contain in_train')
    train = lambda r: r['in_train'].lower() in ('true', '1', 'yes')
    rows = [r for r in all_rows if train(r) != args.debug]
    if args.s0:
        selected = []
        for dataset in ('intphys2', 'intphys_dev'):
            first = next(r for r in rows if r['dataset'] == dataset)
            quad = [r for r in rows if r['dataset'] == dataset and r['quad_id'] == first['quad_id']]
            if len(quad) != 4 or sorted(int(r['label']) for r in quad) != [0, 0, 1, 1]:
                raise ValueError('S0 requires complete 2+2 quadruplets')
            selected.extend(quad)
        rows = selected
    if args.clips:
        ids = args.clips.split(',')
        subset = {r['clip_id']: r for r in rows}
        if set(ids) - subset.keys():
            raise ValueError(f'unknown/ineligible clips: {set(ids) - subset.keys()}')
        rows = [r for r in rows if r['clip_id'] in ids]
    k, n = map(int, args.shard.split('/'))
    if not 0 <= k < n:
        raise ValueError('shard is zero-based k/n')
    rows = rows[k * len(rows)//n:(k+1) * len(rows)//n]
    return rows[:args.limit] if args.limit else rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--row', choices=ROWS, required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--group', choices=['main'], default='main')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--clips')
    ap.add_argument('--s0', action='store_true')
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--manifest', type=Path, default=ROOT/'data/manifests/intphys_manifest_v1.csv')
    ap.add_argument('--frames-dir', type=Path, default=ROOT/'data/intphys_frames')
    ap.add_argument('--output-root', type=Path, default=Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'features/intphys2')
    ap.add_argument('--smoke-fixture', action='store_true', help='allow explicitly separate temporary cache/manifest before G0')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--list-clips', action='store_true')
    args = ap.parse_args()
    if not args.smoke_fixture:
        expected = hashlib.md5(args.manifest.read_bytes()).hexdigest()
        ready = args.manifest.with_name('INTERFACE_READY').read_text().split()[0]
        if ready != expected:
            raise RuntimeError('INTERFACE_READY manifest checksum mismatch')
    elif args.output_root == Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'features/intphys2':
        raise ValueError('temporary smoke fixtures must use a separate --output-root')
    rows = select(args)
    if args.list_clips:
        print(','.join(r['clip_id'] for r in rows))
        return 0

    import numpy as np
    import torch
    from mass_probe.intphys.video_io import atomic_save, complete, load_video, protocol, validate, surprise_metadata
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    module, env, count, dim = ROWS[args.row]
    vae = args.row == 'wanvae_latent'
    layers = ['vae.latent'] if vae else [f'blocks.{i}' for i in range(count)]
    sigmas = ['t0'] if vae else ['t0', 't255', 't671']
    proto, digest = protocol(args.row, layers, sigmas)
    print(json.dumps(dict(event='START', row=args.row, shard=args.shard, clips=len(rows),
                          protocol_hash=digest, protocol=proto, pid=os.getpid(), env=env)), flush=True)
    out = args.output_root/args.row/args.group
    pending = [r for r in rows if not complete(out/(r['clip_id']+'.npz'), digest, layers, sigmas, dim, vae)]
    if args.check_only:
        summaries = []
        for r in rows:
            p = out/(r['clip_id']+'.npz')
            if p.exists():
                with np.load(p, allow_pickle=False) as z:
                    meta = json.loads(str(z['meta_json']))
                    summaries.append(dict(clip_id=r['clip_id'], **meta.get('measurement', {})))
        print(json.dumps(dict(event='CHECK', row=args.row, total=len(rows), missing_or_invalid=[r['clip_id'] for r in pending],
                              clips=summaries, passed=not pending)), flush=True)
        return int(bool(pending))
    if not pending:
        print('COMPLETE: all selected clips validated; no model loaded', flush=True)
        return 0
    for r in pending:
        if not (args.frames_dir/(r['clip_id']+'.npy')).exists():
            raise FileNotFoundError(args.frames_dir/(r['clip_id']+'.npy'))
    pid_dir = Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'logs/pids'
    pid_dir.mkdir(parents=True, exist_ok=True)
    tag = args.row + '_' + ('debug_' if args.debug else '') + args.shard.replace('/', 'of')
    pidfile = pid_dir/(tag+'.pid')
    lock = (pid_dir/(tag+'.lock')).open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pidfile.write_text(str(os.getpid())+'\n')
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    try:
        start_load = time.perf_counter()
        adapter = importlib.import_module(module).Adapter(args.row, device='cuda:0')
        torch.cuda.synchronize()
        load_seconds = time.perf_counter()-start_load
        assert list(adapter.layers) == layers and list(adapter.sigmas) == sigmas and adapter.dim == dim
        description = adapter.describe()
        print(json.dumps(dict(event='MODEL_READY', load_seconds=load_seconds, describe=description)), flush=True)
        for r in pending:
            if STOP:
                break
            start = time.perf_counter()
            x, source_indices, _ = load_video(r, args.frames_dir)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            compute_start = time.perf_counter()
            arrays = adapter.extract(x)
            torch.cuda.synchronize()
            compute_seconds = time.perf_counter()-compute_start
            validate(arrays, layers, sigmas, dim, vae)
            means = arrays['surprise'].mean(axis=(1,2)).tolist() if not vae else None
            measurement = dict(compute_seconds=compute_seconds, seconds_before_write=time.perf_counter()-start,
                               load_seconds=load_seconds, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                               peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                               shapes={k:list(a.shape) for k,a in arrays.items()},
                               dtypes={k:str(a.dtype) for k,a in arrays.items()},
                               surprise_means=means, surprise_increasing=(means[2]>means[1]) if means else None)
            meta = dict(protocol=proto, protocol_hash=digest, row=args.row, model_id=args.row,
                        layers=layers, sigmas=sigmas, **{"T'":17}, resolution=[384,384],
                        pooling_version=proto['pooling_version'], dtype='float16', source_indices=source_indices,
                        cache_indices=list(range(65)), clip_id=r['clip_id'], dataset=r['dataset'],
                        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        surprise_valid_sigmas=[] if vae else ['t255','t671'], noise_seeds=[1000,1001,1002,1003],
                        model_description=description, measurement=measurement,
                        **surprise_metadata(args.row, description))
            atomic_save(out/(r['clip_id']+'.npz'), arrays, meta)
            print(json.dumps(dict(event='CLIP', row=args.row, clip_id=r['clip_id'],
                                  total_seconds=time.perf_counter()-start, **measurement)), flush=True)
            del arrays, x
            if STOP:
                break
            temperature_guard(torch.cuda.get_device_properties(0).uuid)
        print('STOPPED at clip boundary' if STOP else 'COMPLETE', flush=True)
        return 143 if STOP else 0
    finally:
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
