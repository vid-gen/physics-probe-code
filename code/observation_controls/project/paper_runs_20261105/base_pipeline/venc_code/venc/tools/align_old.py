"""Align venc V-JEPA rows with the old IntPhys/SSv2 adapters (read-only import; vjepa_probe env).

python tools/align_old.py --row vjepa2_vitg_384|vjepa21_vitG --n 2
For each clip: (a) SSv2 path: 32 frames (frames32 cache) through ssv2 vjepa_adapter.Adapter.extract;
(b) IntPhys path: 64 frames (65-frame cache) through intphys frame_io.VJEPAEncoder.encode.
Raw per-layer tokens of the old forward are captured with extra hooks on the old blocks; compared with
venc forward_layers on the same frames. Also compares the stored pooled features (feat_global / feat_grid4 fp16).
Old weights path for vjepa2_vitg_384 is redirected in-memory to ROOT/cache/venc_weights (old HF cache was deleted).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get('DATA_ROOT', '.'))
CO = ROOT / 'dinov3' / 'core'
sys.path.insert(0, str(CO / 'src'))
sys.path.insert(0, str(ROOT / 'ssv2_collision_probe' / 'code' / 'extract'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

torch.set_num_threads(4)


def rel(a: torch.Tensor, b: torch.Tensor):
    a, b = a.float(), b.float()
    d = (a - b).norm() / b.norm().clamp_min(1e-12)
    mx = (a - b).abs().max() / b.abs().max().clamp_min(1e-12)
    return float(d), float(mx), bool(torch.equal(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from mass_probe.intphys import frame_io
    from mass_probe.intphys.video_io import pool_grid4, pool_time
    vg = frame_io._genesis_module('vjepa')
    if a.row == 'vjepa2_vitg_384':
        vg.SPECS['vjepa2_vitg_384']['weights'] = ROOT / 'cache/venc_weights/vjepa2_vitg_384'
    import vjepa_adapter as ssv2_adapter
    from venc import load_encoder

    old_io = frame_io.VJEPAEncoder(a.row, 'cuda')
    base = old_io.base
    ssv2 = object.__new__(ssv2_adapter.Adapter)
    ssv2.row, ssv2.frames, ssv2.device, ssv2.base, ssv2.dim = a.row, 32, torch.device('cuda'), base, base.dim
    ssv2.layers, ssv2.sigmas = [f'blocks.{i}' for i in range(base.depth)], []
    new = load_encoder(a.row, 'cuda', torch.bfloat16)
    assert new.spec['layer_names'] == ssv2.layers

    raw = {}

    def mk(i):
        def h(_m, _i, o):
            raw[i] = (o[0] if isinstance(o, tuple) else o).detach().clone()
        return h

    res = dict(row=a.row, clips=[])
    ssv2_files = sorted((ROOT / 'ssv2_collision_probe/data/frames32').glob('*.npy'))[:a.n]
    ip_files = sorted((ROOT / 'data/intphys_frames').glob('*.npy'))[:a.n]
    for path_name, files in (('ssv2_32f', ssv2_files), ('intphys_64f', ip_files)):
        for f in files:
            rgb = np.load(f)
            hs = [b.register_forward_hook(mk(i)) for i, b in enumerate(base.blocks)]
            raw.clear()
            try:
                if path_name == 'ssv2_32f':
                    x01 = torch.from_numpy(np.array(rgb[:32])).permute(0, 3, 1, 2).float().div_(255)
                    old_pool = ssv2.extract(x01)
                    frames = rgb[:32]
                else:
                    old_pool = old_io.encode(rgb)
                    frames = rgb[:64]
            finally:
                for h in hs:
                    h.remove()
            grids = new.forward_layers(frames)
            per = []
            for i, g in enumerate(grids):
                o = raw[i][0].reshape(g.shape)
                rr, mx, eq = rel(g, o)
                ng = pool_time(g).to('cpu', torch.float16).numpy()
                nc = pool_grid4(g).to('cpu', torch.float16).numpy()
                og = old_pool['feat_global'][i, 0][:ng.shape[0]]
                oc = old_pool['feat_grid4'][i, 0][:nc.shape[0]]
                per.append(dict(layer=i, raw_rel_fro=rr, raw_rel_max=mx, raw_equal=eq,
                                pooled_global_equal=bool(np.array_equal(ng, og)),
                                pooled_grid4_equal=bool(np.array_equal(nc, oc)),
                                pooled_max_abs=float(max(np.abs(ng.astype(np.float32) - og).max(),
                                                         np.abs(nc.astype(np.float32) - oc).max()))))
            res['clips'].append(dict(path=path_name, clip=f.name, layers=per,
                                     max_raw_rel_fro=max(p['raw_rel_fro'] for p in per),
                                     max_raw_rel_max=max(p['raw_rel_max'] for p in per),
                                     all_raw_equal=all(p['raw_equal'] for p in per),
                                     all_pooled_equal=all(p['pooled_global_equal'] and p['pooled_grid4_equal'] for p in per)))
            c = res['clips'][-1]
            print(f'{a.row} {path_name} {f.name}: raw max rel(fro) {c["max_raw_rel_fro"]:.3e} '
                  f'max rel(maxabs) {c["max_raw_rel_max"]:.3e} bitwise={c["all_raw_equal"]} pooled_equal={c["all_pooled_equal"]}',
                  flush=True)
    out = Path(a.out or Path(__file__).resolve().parents[1] / 'align' / f'{a.row}.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
