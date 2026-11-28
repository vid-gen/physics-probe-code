"""venc: shared frozen video-encoder adapter layer (video fill plan v1.0 §4, an earlier pipeline stage-A).

    from venc import load_encoder
    enc = load_encoder('vjepa2_vitg_384', device='cuda', dtype=torch.bfloat16)
    grids = enc.forward_layers(frames_uint8, layers=None, input_res=384)   # list of (T', h, w, D)

Import with VE/code on sys.path (sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'release_video_encoders/code'))).
Env per checkpoint: registry.CKPTS[id]['env'] (vjepa_probe; VideoPrism -> videoprism_jax).
READY/<ckpt_id>.json marks checkpoints that passed the GPU smoke test.
"""
from __future__ import annotations

import os
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.dont_write_bytecode = True

from .registry import CKPT_IDS, CKPTS, VENC_DIR, ckpt_env

READY_DIR = VENC_DIR / 'READY'


def load_encoder(ckpt_id: str, device='cuda', dtype=None):
    import torch
    if ckpt_id not in CKPTS:
        raise KeyError(f'unknown ckpt_id {ckpt_id!r}; known: {CKPT_IDS}')
    dtype = dtype or torch.bfloat16
    fam = CKPTS[ckpt_id]['family']
    if fam == 'vjepa2_hf':
        from .vjepa import VJEPA2HF as cls
    elif fam == 'vjepa21':
        from .vjepa import VJEPA21 as cls
    elif fam == 'videomaev2':
        from .videomae import VideoMAEv2 as cls
    elif fam == 'qwen3vl':
        from .qwen import Qwen3VLVision as cls
    elif fam == 'videoprism':
        from .videoprism_jax import VideoPrismEncoder as cls
    else:
        raise ValueError(fam)
    return cls(ckpt_id, device=device, dtype=dtype)


def ready(ckpt_id: str) -> bool:
    return (READY_DIR / f'{ckpt_id}.json').exists()


__all__ = ['load_encoder', 'ready', 'CKPTS', 'CKPT_IDS', 'ckpt_env', 'READY_DIR']
