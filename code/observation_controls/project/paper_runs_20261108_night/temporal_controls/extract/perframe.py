#!/usr/bin/env python
"""an earlier pipeline stage: per-frame features of the per-frame models (DINOv3-L, VGGT-1B) on the Genesis main set, every layer.

Each frame is encoded on its own (batch = 1, the feature of a frame depends only on that frame), exactly as the previous
rounds' extractor (dinov3/core/scripts/genesis/perframe_extractor/ei2_core.py, imported read-only; all-layer spec patch = extract_ei2_T.py).  We store, for frames 0..32 of every video (33 frames; gravity videos have 33 frames in total):
  target (33, L, Dmax) float32 : per-frame target-mask weighted token mean (ei2_core.area_weights + pool.pool_framewise 'per')
  global (33, L, Dmax) float16 : per-frame mean of all tokens
  (VGGT: enc 1024-d zero-padded to 2048 as before.)
Every time-pooled input condition is then a frame-index average of these (pfeat.py):
  ordered target = mean over the window's 32 sampled frames; repeated first / last frame = that frame's vector;
  two-frame-block shuffle = same multiset of frames -> identical target to ordered (time average); this holds for both windows
  (w32: frames 0..31; old: rint(linspace(0,32,32)) = 0..15,17..32).
Output T4/features/genesis_main/perframe/<model>_frame/<episode_id>.npz (atomic write, idempotent, SIGTERM -> finish episode).
usage: python -I perframe.py --model dinov3_vitl16|vggt_1b [--shard k/n] [--limit N]
"""
from __future__ import annotations

import argparse
import dataclasses as _dc
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get('DATA_ROOT', '.'))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), "dinov3/core/src"))
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'dinov3/core/scripts/genesis/perframe_extractor'))
sys.path.append(os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261105/base_pipeline/third_party/vggt_src'))
import numpy as np
import ei2_core as C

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
    raise SystemExit(f"no all-layer recipe for {model}")


C.get_spec = _all_layer_spec
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from mass_probe.genesis import data as D

T4 = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261108_night'))
OUT = T4 / 'features/genesis_main/perframe'
NF = 33
WM = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), "dinov3/core/env_setup/weights_manifest_genesis_perframe.json"))
STOP = {'f': False}


def _stop(*_):
    STOP['f'] = True


def done(path, row):
    try:
        with np.load(path, allow_pickle=False) as d:
            return str(d['episode_id']) == row['episode_id'] and str(d['video_sha']) == row['video_sha'] and d['target'].shape[0] == NF
    except Exception:
        return False


@torch.no_grad()
def episode(ext, spec, row):
    path = D.episode_dir(row) / 'video.npz'
    with np.load(path, allow_pickle=False) as d:
        rgb, mask = d['rgb'][:NF].copy(), d['target_mask'][:NF].copy()
    assert len(rgb) == NF
    idx = np.arange(NF)
    x = C.frames_to_input(rgb, idx, spec)
    _, m_u = D.prepare(rgb, mask, idx, D.SIZE)
    maps = C.encode_unique(ext, spec, x)
    dmax = max(int(v.shape[-1]) for v in maps.values())
    L = len(spec.positions)
    tgt = np.zeros((NF, L, dmax), np.float32)
    glb = np.zeros((NF, L, dmax), np.float32)
    for li, p in enumerate(spec.positions):
        z = maps[p].float()
        gh, gw, Cd = (int(s) for s in z.shape[1:])
        w = C.area_weights(m_u, (gh, gw)).to(z.device).reshape(NF, -1)
        assert (w.sum(1) > 0).all(), 'frame with empty mask'
        zt = z.reshape(NF, -1, Cd)
        per = (zt * w[:, :, None]).sum(1) / w.sum(1)[:, None]
        tgt[:, li, :Cd] = per.cpu().numpy()
        glb[:, li, :Cd] = zt.mean(1).cpu().numpy()
    assert np.isfinite(tgt).all() and np.isfinite(glb).all()
    return tgt, glb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['dinov3_vitl16', 'vggt_1b'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    wm = json.loads(WM.read_text())["models"].get(a.model)
    assert wm, "Missing model entry in weights manifest"
    t0 = time.time()
    spec, ext = C.build(a.model, "cuda:0")
    out = OUT / f'{a.model}_frame'
    out.mkdir(parents=True, exist_ok=True)
    proto = dict(model=a.model, positions=list(spec.positions), frames=list(range(NF)), side=C.GEOM[a.model]['side'],
                 weights={p: v["sha256"] for p, v in wm["files"].items()}, code='T4/temporal_controls/extract/perframe.py + ei2_core (read-only)')
    (out / f'protocol_{a.shard.replace("/", "of")}.json').write_text(json.dumps(proto, indent=1))
    rows = D.load_manifest()
    k, n = (int(v) for v in a.shard.split('/'))
    rows = [r for i, r in enumerate(rows) if i % n == k]
    if a.limit:
        rows = rows[:a.limit]
    print(f"[load] {time.time() - t0:.0f}s rows={len(rows)} positions={len(spec.positions)}", flush=True)
    t1, nn = time.time(), 0
    for i, row in enumerate(rows):
        p = out / f"{row['episode_id']}.npz"
        if done(p, row):
            continue
        tgt, glb = episode(ext, spec, row)
        tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
        with open(tmp, 'wb') as f:
            np.savez(f, target=tgt, **{'global': glb.astype(np.float16)}, episode_id=np.array(row['episode_id']),
                     video_sha=np.array(row['video_sha']), task=np.array(row['task']), frames=np.arange(NF),
                     axis=np.array(list(spec.positions)))
        os.replace(tmp, p)
        nn += 1
        if nn % 50 == 1 or STOP['f']:
            print(f"[{time.strftime('%F %T')}] {i + 1}/{len(rows)} new={nn} avg={(time.time() - t1) / nn:.2f}s "
                  f"peakGB={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
        if STOP['f']:
            print('[stop] signal; exit after episode', flush=True)
            sys.exit(3)
    nd = sum(done(out / f"{r['episode_id']}.npz", r) for r in rows)
    print(f"[end] {time.strftime('%F %T')} done={nd}/{len(rows)} new={nn} sec={time.time() - t1:.0f}", flush=True)
    if nd == len(rows):
        print('ALL_DONE', flush=True)
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()
