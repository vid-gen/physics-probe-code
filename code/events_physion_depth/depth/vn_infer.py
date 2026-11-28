"""VDA-B native depth inference. One product per (variant x sequence x setting); idempotent (skipped if raw/<setting>.json exists).

Settings (all with the official 518 input, official transform, fp16 autocast, via vda_gs.native_depth):
  offline          whole-sequence offline: official infer_video_depth (32-frame windows, overlap 10, key-frame scale alignment)
  stream           streaming: official video_depth_stream.infer_video_depth_one from frame 0 (cached temporal hidden state)
  current          current frame only: streaming state reset before each frame (T=1, official first-frame path, no context)
  reverse          reversed: frame order reversed, offline, outputs restored to the original order
  shuffle_s{0,1,2} shuffled: np.random.default_rng(seed).permutation, offline, outputs restored to the original order
  stream_from{24,32} streaming warm-up control: cold-start streaming from frame 24 / 32 (with stream: warm-up K=32/8/0,
                   scored frames = frame 32 onwards)
Products: OUT/<variant>/<seq>/raw/<setting>.npy (float16, (n,H,W), raw relative disparity at native resolution) + <setting>.json
  (covered frames, permutation, timing, audit).
Audit: offline repeated once on the whole sequence (bitwise / max diff); stream repeated on the first 64 frames; float16
  quantisation error; finiteness / non-negativity."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_data as D

ALL_SETTINGS = ['offline', 'stream', 'current', 'reverse', 'shuffle_s0', 'shuffle_s1', 'shuffle_s2',
                'stream_from24', 'stream_from32']
WARM_START = 32
VERSION = 'vn_infer v1.0'


def kind_of(setting):
    return 'stream' if setting.startswith('stream') or setting == 'current' else 'batch'


def run_setting(V, models, frames, setting):
    n = len(frames)
    t0 = time.time()
    perm = None
    covered = np.arange(n)
    if setting == 'offline':
        d = V.native_depth(frames, 'batch', models['batch'])
    elif setting == 'stream':
        d = V.native_depth(frames, 'stream', models['stream'])
    elif setting == 'current':
        d = V.native_depth(frames, 'current', models['stream'])
    elif setting == 'reverse':
        perm = np.arange(n)[::-1].copy()
    elif setting.startswith('shuffle_s'):
        perm = np.random.default_rng(int(setting[len('shuffle_s'):])).permutation(n)
    elif setting.startswith('stream_from'):
        st = int(setting[len('stream_from'):])
        covered = np.arange(st, n)
        d = V.native_depth(frames[st:], 'stream', models['stream'])
    else:
        raise ValueError(setting)
    if perm is not None:
        dp = V.native_depth(frames[perm], 'batch', models['batch'])
        d = np.empty_like(dp)
        d[perm] = dp
    return d, covered, perm, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=D.VARIANTS)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--settings', nargs='+', default=ALL_SETTINGS)
    ap.add_argument('--no_repeat', action='store_true')
    a = ap.parse_args()
    import cv2
    cv2.setNumThreads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    od = D.seq_out(a.variant, a.seq) / 'raw'
    od.mkdir(parents=True, exist_ok=True)
    todo = [s for s in a.settings if not (od / f'{s}.json').exists()]
    print(f'[vn_infer] {a.variant}/{a.seq} todo={todo}', flush=True)
    if not todo:
        return
    spec = D.build_spec(a.variant, a.seq)
    D.write_assoc_csv(spec, D.seq_out(a.variant, a.seq) / 'assoc.csv')
    t0 = time.time()
    frames = D.load_rgb(spec['rgb_paths'])
    print(f'[vn_infer] loaded {frames.shape} in {time.time() - t0:.1f}s', flush=True)
    import torch
    import vda_gs as V
    models = {}
    for k in sorted({kind_of(s) for s in todo}):
        models[k] = V.load(k)
    for s in todo:
        torch.cuda.reset_peak_memory_stats()
        d, covered, perm, sec = run_setting(V, models, frames, s)
        assert d.shape == (len(covered),) + frames.shape[1:3], d.shape
        h = d.astype(np.float16)
        rel16 = float(np.max(np.abs(h.astype(np.float32) - d) / np.maximum(np.abs(d), 1e-6)))
        meta = dict(version=VERSION, variant=a.variant, seq=a.seq, setting=s, n_frames_input=len(covered),
                    covered_eval_idx=[int(x) for x in covered], perm=None if perm is None else [int(x) for x in perm],
                    seconds=sec, sec_per_frame=sec / len(covered), peak_vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                    shape=list(d.shape), dtype_saved='float16', fp16_max_rel_err=rel16,
                    finite=bool(np.isfinite(d).all()), n_negative=int((d < 0).sum()),
                    min=float(d.min()), max=float(d.max()), mean=float(d.mean()),
                    model=dict(ckpt=str(V.CKPT), sha256=V.CKPT_SHA, repo_commit=V.REPO_COMMIT, hf_revision=V.HF_REVISION,
                               kind=kind_of(s), input_size=518, fp32=False),
                    )
        if not a.no_repeat and s in ('offline', 'stream'):
            if s == 'offline':
                d2 = V.native_depth(frames, 'batch', models['batch']); ref = d
            else:
                d2 = V.native_depth(frames[:64], 'stream', models['stream']); ref = d[:64]
            meta['repeat'] = dict(n_frames=len(d2), bitwise=bool(np.array_equal(d2, ref)),
                                  max_abs=float(np.max(np.abs(d2 - ref))),
                                  max_rel=float(np.max(np.abs(d2 - ref) / np.maximum(np.abs(ref), 1e-6))))
            del d2
        np.save(od / f'{s}.npy', h)
        tmp = od / f'{s}.json.tmp'
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, od / f'{s}.json')
        print(f'[vn_infer] {s}: {sec:.1f}s ({sec / len(covered) * 1000:.1f} ms/frame) peak {meta["peak_vram_gb"]:.1f}G '
              f'range [{meta["min"]:.3f},{meta["max"]:.3f}] repeat={meta.get("repeat")}', flush=True)


if __name__ == '__main__':
    main()
