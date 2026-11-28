"""GPU smoke test for one checkpoint (plan §6 S2-style, ≤5 samples, single process).

python -m venc.smoke --ckpt <id> --n 2 --res 384 --frames 32 [--write-ready] [--device cuda]
Run from VE/code with the checkpoint's env (registry env). Frames: real cached clips
(frames 1..32 -> SSv2 frames32 cache; 33..64 -> IntPhys 65-frame cache), uint8 384x384.
Prints per-layer shapes, timings and peak GPU memory; --write-ready writes READY/<ckpt>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
SSV2 = ROOT / 'ssv2_collision_probe' / 'data' / 'frames32'
INTPHYS = ROOT / 'data' / 'intphys_frames'


def clips(n: int, frames: int):
    import numpy as np
    if frames <= 32:
        files = sorted(SSV2.glob('*.npy'))[:n]
    else:
        files = sorted(INTPHYS.glob('*.npy'))[:n]
    out = []
    for f in files:
        a = np.load(f, mmap_mode='r')
        out.append((f.name, np.ascontiguousarray(a[:frames])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--res', type=int, default=None)
    ap.add_argument('--frames', type=int, default=32)
    ap.add_argument('--extra', default='', help='extra FRAMESxRES configs in the same process, e.g. 64x384,16x256,1x256')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dtype', default='bf16', choices=['bf16', 'fp32'])
    ap.add_argument('--write-ready', action='store_true')
    ap.add_argument('--mem-peak-gb', type=float, default=None, help='host RAM estimate for the guard')
    a = ap.parse_args()
    assert a.n <= 5

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from venc.registry import CKPTS
    from venc import guard
    spec0 = CKPTS[a.ckpt]
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(guard.emptiest_gpu())
    wpath = Path(spec0['weights'])
    wsize = (sum(p.stat().st_size for p in wpath.rglob('*') if p.is_file()) if wpath.is_dir()
             else wpath.resolve().stat().st_size) / 2**30
    mem0 = guard.check_mem(a.mem_peak_gb or (2 * wsize + 20))

    import numpy as np
    import torch
    torch.set_num_threads(4)
    from venc import load_encoder, READY_DIR
    dtype = torch.bfloat16 if a.dtype == 'bf16' else torch.float32
    t0 = time.time()
    enc = load_encoder(a.ckpt, device=a.device, dtype=dtype)
    load_s = time.time() - t0
    is_jax = spec0['family'] == 'videoprism'
    configs = [(a.frames, a.res)] + [tuple(int(v) for v in c.split('x')) for c in a.extra.split(',') if c]
    smokes = []
    for frames_c, res_c in configs:
        a.frames, a.res = frames_c, res_c
        if not is_jax:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        else:
            enc.reset_peak()
        geo = enc.geometry(a.res)
        data = clips(a.n, a.frames)
        times, shapes, stats = [], None, []
        for name, fr in data:
            if not is_jax:
                torch.cuda.synchronize()
            t1 = time.time()
            grids = enc.forward_layers(fr, input_res=a.res)
            if not is_jax:
                torch.cuda.synchronize()
            dt = time.time() - t1
            times.append(dt)
            shapes = [tuple(g.shape) for g in grids]
            fin = all(bool(torch.isfinite(g.float()).all()) for g in grids)
            norms = [float(g.float().norm(dim=-1).mean()) for g in grids]
            stats.append(dict(clip=name, seconds=round(dt, 3), finite=fin, mean_token_norm_first_last=[norms[0], norms[-1]]))
            if not fin:
                raise SystemExit(f'non-finite output on {name}')
            del grids
        if is_jax:
            peak = enc.peak_mem_gb()
        else:
            peak = torch.cuda.max_memory_allocated() / 2**30
        uniq = sorted(set(shapes))
        print(f'[{a.ckpt}] load {load_s:.1f}s  geometry {geo}')
        print(f'[{a.ckpt}] {len(shapes)} layers; shapes: ' + '; '.join(f'{s} x{shapes.count(s)}' for s in uniq))
        print(f'[{a.ckpt}] forward s/clip: {[round(t, 3) for t in times]}  peak GPU {peak:.2f} GiB  '
              f'host free before {mem0["free_gb"]:.0f} GiB')
        rec = dict(ckpt_id=a.ckpt, env=spec0['env'], spec=enc.spec, smoke=dict(
            n=a.n, frames=a.frames, res_requested=a.res, geometry=geo, layer_shapes=[list(s) for s in uniq],
            n_layers=len(shapes), load_seconds=round(load_s, 2), forward_seconds=[round(t, 3) for t in times],
            forward_seconds_warm=round(float(np.mean(times[1:])) if len(times) > 1 else times[0], 3),
            peak_gpu_gib=round(peak, 2), dtype=a.dtype, clips=stats,
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), date=time.strftime('%Y-%m-%d %H:%M:%S')))
        smokes.append(rec['smoke'])
    if a.write_ready:
        READY_DIR.mkdir(exist_ok=True)
        p = READY_DIR / f'{a.ckpt}.json'
        old = json.loads(p.read_text()) if p.exists() else {}
        runs = old.get('smoke_runs', [])
        keys = {(r['frames'], r['res_requested']) for r in smokes}
        runs = [r for r in runs if (r['frames'], r['res_requested']) not in keys] + smokes
        rec['smoke_runs'] = runs
        rec.pop('smoke')
        al = Path(__file__).resolve().parent / 'align' / f'{a.ckpt}.json'
        if al.exists():
            aj = json.loads(al.read_text())
            rec['old_adapter_alignment'] = dict(file=str(al), clips=[
                dict(path=c['path'], clip=c['clip'], max_raw_rel_fro=c['max_raw_rel_fro'],
                     max_raw_rel_max=c['max_raw_rel_max'], bitwise=c['all_raw_equal'],
                     pooled_equal=c['all_pooled_equal']) for c in aj['clips']])
        p.write_text(json.dumps(rec, indent=1, default=str))
        print('wrote', p)



if __name__ == '__main__':
    main()
