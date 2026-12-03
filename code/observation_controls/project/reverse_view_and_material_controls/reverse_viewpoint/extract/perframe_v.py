#!/usr/bin/env python
"""an earlier pipeline stage: per-frame features (frames 0..32, all layers) of DINOv3-L / VGGT-1B = the night round's temporal_controls/extract/perframe.py
(imported read-only, numerics unchanged) with vstore's view (V_VIEW) and batch filter (V_TASKS); output
T5/features/genesis_rv/<V_VIEW>/perframe/<model>_frame/<episode_id>.npz.
  --reverse-check K : encoder-level check of time-reversal for the first K rows of the shard: frames 31..0 are fed to the encoder
     in reversed order (each frame batch = 1, as in the extractor), pooled, and compared per frame and as the 32-frame time mean
     with the stored forward per-frame features; writes <out>/reverse_check_<shard>.json.
usage: V_WIN=w32 V_VIEW=orig python -I perframe_v.py --model dinov3_vitl16 --shard 0/3 [--reverse-check 4]
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/extract'))
import vstore
import perframe as PFR
import numpy as np
import torch

PFR.OUT = vstore.FEAT.parent / 'perframe'
D, C = PFR.D, PFR.C


@torch.no_grad()
def encode_order(ext, spec, rgb, mask):
    NF = len(rgb)
    idx = np.arange(NF)
    x = C.frames_to_input(rgb, idx, spec)
    _, m_u = D.prepare(rgb, mask, idx, D.SIZE)
    maps = C.encode_unique(ext, spec, x)
    out = []
    for p in spec.positions:
        z = maps[p].float()
        gh, gw, Cd = (int(s) for s in z.shape[1:])
        w = C.area_weights(m_u, (gh, gw)).to(z.device).reshape(NF, -1)
        zt = z.reshape(NF, -1, Cd)
        out.append(((zt * w[:, :, None]).sum(1) / w.sum(1)[:, None]).cpu().numpy())
    return out


def reverse_check(model, shard, k):
    import json as _j
    spec, ext = C.build(model, 'cuda:0')
    rows = D.load_manifest()
    a, n = (int(v) for v in shard.split('/'))
    rows = [r for i, r in enumerate(rows) if i % n == a][:k]
    rep = []
    for row in rows:
        with np.load(D.episode_dir(row) / 'video.npz', allow_pickle=False) as d:
            rgb, mask = d['rgb'][:32].copy(), d['target_mask'][:32].copy()
        rev = encode_order(ext, spec, rgb[::-1].copy(), mask[::-1].copy())
        with np.load(PFR.OUT / f'{model}_frame' / f"{row['episode_id']}.npz") as d:
            fwd = d['target'][:32]
        per_frame, mean_abs, mean_rel = [], [], []
        for li, r in enumerate(rev):
            f = fwd[:, li, :r.shape[1]].astype(np.float64)
            rr = r[::-1].astype(np.float64)
            per_frame.append(float(np.abs(rr - f).max()))
            dm = np.abs(r.astype(np.float64).mean(0) - f.mean(0))
            mean_abs.append(float(dm.max()))
            mean_rel.append(float(dm.max() / (np.abs(f.mean(0)).max() + 1e-12)))
        rep.append(dict(episode_id=row['episode_id'], per_frame_max_abs=max(per_frame), time_mean_max_abs=max(mean_abs),
                        time_mean_max_rel=max(mean_rel)))
        print(rep[-1], flush=True)
    (PFR.OUT / f'{model}_frame' / f"reverse_check_{shard.replace('/', 'of')}.json").write_text(_j.dumps(rep, indent=1))


if __name__ == '__main__':
    if '--reverse-check' in sys.argv:
        i = sys.argv.index('--reverse-check')
        m = sys.argv[sys.argv.index('--model') + 1]
        sh = sys.argv[sys.argv.index('--shard') + 1] if '--shard' in sys.argv else '0/1'
        reverse_check(m, sh, int(sys.argv[i + 1]))
    else:
        PFR.main()
