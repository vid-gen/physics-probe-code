"""venc self-tests (vjepa_probe env, GPU). python tools/selftest.py <test> ; writes align/selftest_<test>.json

  videomae_pos   : generalised adapt_position == Genesis position_adapter.adapt_position (patch 16, 32x384 and 64x384)
  videomae_attn  : VideoMAEv2-B sdpa vs untouched official attention, per-layer rel error (32x384, 1 SSv2 clip)
  vjepa2_rope    : HF V-JEPA 2-L-256 at 256: repo true-grid RoPE ids == HF config-grid ids (bitwise)
  qwen_pack      : venc Qwen packing == Qwen3VLVideoProcessor(do_resize/do_rescale off) (bitwise), 384 and 256
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
VENC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VENC.parent))
ROOT = Path(os.environ.get('DATA_ROOT', '.'))
PKG = ROOT / 'genesis_controlled_pack' / '03_code_and_protocol'

import numpy as np
import torch

torch.set_num_threads(4)


def clip(frames=32):
    f = sorted((ROOT / 'ssv2_collision_probe/data/frames32').glob('*.npy'))[0]
    return np.ascontiguousarray(np.load(f)[:frames])


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm()), float((a - b).abs().max() / b.abs().max())


def t_videomae_pos():
    from venc.videomae import adapt_position, official_module
    spec = importlib.util.spec_from_file_location('genesis_position_adapter', PKG /
                                                  'physics_allmodels_32x384_20260923/genesis_core/position_adapter.py')
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    table = official_module().get_sinusoid_encoding_table(8 * 14 * 14, 768)
    out = {}
    for fr, sz in ((32, 384), (64, 384), (16, 256)):
        a = adapt_position(table, fr, sz, 16, 8, 14)
        b = g.adapt_position(table, fr, sz)
        out[f'{fr}x{sz}'] = bool(torch.equal(a, b))
    return out


def t_videomae_attn():
    from venc import load_encoder
    x = clip(32)
    res = {}
    grids = {}
    for impl in ('official', 'sdpa'):
        os.environ['VENC_VIDEOMAE_ATTN'] = impl
        enc = load_encoder('videomaev2_b', 'cuda')
        torch.cuda.reset_peak_memory_stats()
        grids[impl] = [g.float().cpu() for g in enc.forward_layers(x)]
        res[f'peak_gib_{impl}'] = torch.cuda.max_memory_allocated() / 2**30
        enc.close()
    per = [rel(s, o) for s, o in zip(grids['sdpa'], grids['official'])]
    res['per_layer_rel_fro'] = [p[0] for p in per]
    res['per_layer_rel_max'] = [p[1] for p in per]
    res['max_rel_fro'] = max(p[0] for p in per)
    res['max_rel_max'] = max(p[1] for p in per)
    return res


def t_vjepa2_rope():
    from venc import load_encoder
    enc = load_encoder('vjepa2_vitl_256', 'cuda')
    x = clip(16)
    a = enc.forward_layers(x, input_res=256)
    assert enc.last_rope_patched is False
    orig = enc._set_rope
    def forced(t, gh, gw):
        import types
        from venc.vjepa import _true_grid_position_ids
        for m in enc.attn:
            m._venc_true_grid = (t, gh, gw)
            m.get_position_ids = types.MethodType(_true_grid_position_ids, m)
        return True
    enc._set_rope = forced
    b = enc.forward_layers(x, input_res=256)
    enc._set_rope = orig
    c = enc.forward_layers(x, input_res=384)
    return dict(bitwise_equal_at_config_grid=all(torch.equal(u, v) for u, v in zip(a, b)),
                patched_at_384=enc.last_rope_patched, shape_384=list(c[0].shape))


def t_qwen_pack():
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    from venc import load_encoder
    enc = load_encoder('qwen3vl_2b_vis', 'cuda')
    vp = json.loads((Path(enc.static['weights']) / 'video_preprocessor_config.json').read_text())
    proc = Qwen3VLVideoProcessor(**vp)
    out = {}
    for side in (384, 256):
        x = torch.from_numpy(clip(32)).permute(0, 3, 1, 2).float().div(255)
        if side != 384:
            x = torch.nn.functional.interpolate(x, size=(side, side), mode='bilinear', align_corners=False,
                                                antialias=True)
        e = proc(videos=[x], do_resize=False, do_rescale=False, do_sample_frames=False, return_tensors='pt')
        p, g = enc.pack(x.cuda())
        out[str(side)] = dict(equal=bool(torch.equal(e['pixel_values_videos'], p.cpu())),
                              max_abs=float((e['pixel_values_videos'] - p.cpu()).abs().max()),
                              grid_proc=e['video_grid_thw'].tolist(), grid_venc=g.tolist())
    return out


if __name__ == '__main__':
    name = sys.argv[1]
    r = globals()[f't_{name}']()
    out = VENC / 'align' / f'selftest_{name}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print(name, json.dumps({k: v for k, v in r.items() if not k.startswith('per_layer')})[:800])
