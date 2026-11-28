"""V-JEPA 2.1 native predictor core (generalised to the B student).

Copied function-for-function from the read-only original
  the native-predictor script of the Genesis controlled-experiment package (genesis_physics_probe_20260828/scripts/experiment_20260910_native.py)
(make_masks, normalize_rgb, context_rgb, predict_prefix, teacher_future, future_union_weights, score_tokens,
load_models).  Only change: load_models/construct_* take the student size ('large' | 'base') so the 2.1-B
distilled student (same ViT-G teacher, same 1664-d predictor output) runs the same protocol.
Official code: official facebookresearch/vjepa2 repository @204698b (app/vjepa_2_1).  Weights: MODEL_ROOT/cache/venc_weights.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import os as _os
MODEL_ROOT = Path(_os.environ.get('MODEL_ROOT', 'models'))
REPO = Path(_os.environ.get('VJEPA2_REPO', MODEL_ROOT / 'third_party' / 'vjepa2'))
W = MODEL_ROOT / 'cache' / 'venc_weights'
STUDENTS = {
    'vjepa21_vitl': dict(size='large', embed_dim=1024, path=W / 'vjepa21_vitl' / 'vjepa2_1_vitl_dist_vitG_384.pt'),
    'vjepa21_vitb': dict(size='base', embed_dim=768, path=W / 'vjepa21_vitb' / 'vjepa2_1_vitb_dist_vitG_384.pt'),
}
TEACHER = W / 'vjepa21_vitG' / 'vjepa2_1_vitG_384.pt'
FRAMES, PREFIX, RESOLUTION, PATCH, TUBELET = 64, 32, 384, 16, 2


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def clean_state(state):
    return {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}


@contextmanager
def empty_parameters():
    register = torch.nn.Module.register_parameter

    def on_register(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to('meta'), requires_grad=parameter.requires_grad)
        register(module, name, parameter)
    with patch.object(torch.nn.Module, 'register_parameter', on_register):
        yield


def official_modules(repo=REPO):
    sys.dont_write_bytecode = True
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from app.vjepa_2_1.models import vision_transformer, predictor
    return vision_transformer, predictor


def construct_encoder(size='large', repo=REPO):
    module, _ = official_modules(repo)
    constructor = {'large': module.vit_large, 'base': module.vit_base,
                   'teacher': module.vit_gigantic_xformers}[size]
    return constructor(img_size=(384, 384), patch_size=16, num_frames=64,
                       tubelet_size=2, use_rope=True, use_sdpa=True,
                       use_silu=False, wide_silu=True, uniform_power=False,
                       img_temporal_dim_size=1, interpolate_rope=True,
                       modality_embedding=True, n_output_distillation=1)


def construct_predictor(embed_dim=1024, repo=REPO):
    _, module = official_modules(repo)
    return module.vit_predictor(img_size=(384, 384), patch_size=16, num_frames=64,
        tubelet_size=2, embed_dim=embed_dim, predictor_embed_dim=384, teacher_embed_dim=1664,
        depth=12, num_heads=12, use_mask_tokens=True, num_mask_tokens=8,
        n_output_distillation=1, return_all_tokens=True, use_rope=True, use_sdpa=True,
        uniform_power=False, use_silu=False, wide_silu=True, img_temporal_dim_size=1)


def load_student(student='vjepa21_vitl', device='cuda'):
    s = STUDENTS[student]
    payload = torch.load(s['path'], map_location='cpu', weights_only=True, mmap=True)
    with empty_parameters():
        encoder = construct_encoder(s['size'])
        predictor = construct_predictor(s['embed_dim'])
    encoder.load_state_dict(clean_state(payload['ema_encoder']), strict=True, assign=True)
    encoder.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    predictor.load_state_dict(clean_state(payload['predictor']), strict=True, assign=True)
    predictor.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    del payload
    gc.collect()
    return encoder, predictor


def load_teacher(device='cuda'):
    payload = torch.load(TEACHER, map_location='cpu', weights_only=True, mmap=True)
    with empty_parameters():
        encoder = construct_encoder('teacher')
    encoder.load_state_dict(clean_state(payload['target_encoder']), strict=True, assign=True)
    encoder.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    del payload
    gc.collect()
    return encoder


def make_masks(prefix=PREFIX, frames=FRAMES, resolution=RESOLUTION, mode='ordered', device='cpu'):
    if prefix % TUBELET or frames % TUBELET or not 0 < prefix < frames:
        raise ValueError('the history boundary must fall on a two-frame tubelet boundary')
    spatial = (resolution // PATCH) ** 2
    start = (prefix - TUBELET) // TUBELET * spatial if mode == 'terminal' else 0
    context = torch.arange(start, prefix // TUBELET * spatial, device=device)[None]
    future = torch.arange(prefix // TUBELET * spatial, frames // TUBELET * spatial, device=device)[None]
    if context.max() >= future.min():
        raise AssertionError('history and future tokens overlap')
    return context, future


def normalize_rgb(rgb, device):
    value = torch.from_numpy(np.ascontiguousarray(rgb)).permute(3, 0, 1, 2)[None].to(device, torch.float32) / 255
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None, None]
    return (value - mean) / std


def context_rgb(rgb, mode='ordered', seed=910):
    result = np.zeros_like(rgb)
    history = rgb[:PREFIX].copy()
    if mode == 'repeat_first':
        history[:] = history[0]
    elif mode == 'repeat_last':
        history[:] = history[-1]
    elif mode == 'repeat_terminal':
        history = np.tile(history[-TUBELET:], (PREFIX // TUBELET, 1, 1, 1))
    elif mode == 'shuffle':
        order = np.random.default_rng(seed).permutation(PREFIX // TUBELET)
        history = history.reshape(PREFIX // TUBELET, TUBELET, *history.shape[1:])[order].reshape(history.shape)
    elif mode not in ('ordered', 'terminal'):
        raise ValueError(mode)
    result[:PREFIX] = history
    return result


@torch.inference_mode()
def predict_prefix(encoder, predictor, rgb, mode='ordered', raw_mask_audit=False):
    device = next(encoder.parameters()).device
    convolution = encoder.patch_embed.proj
    assert tuple(convolution.kernel_size) == tuple(convolution.stride) == (2, 16, 16)
    visible, future = make_masks(mode=mode, device=device)
    x = normalize_rgb(rgb if raw_mask_audit else context_rgb(rgb, mode), device)
    first_block_tokens = []
    handle = encoder.blocks[0].register_forward_pre_hook(lambda _m, args: first_block_tokens.append(args[0].shape[1]))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = encoder(x, masks=[visible])
            predicted, _ = predictor(z, [visible], [future], mask_index=1)
    finally:
        handle.remove()
    assert first_block_tokens == [visible.shape[1]], first_block_tokens
    assert predicted.shape == (1, future.shape[1], 1664), predicted.shape
    return predicted.detach().cpu(), {'first_block_tokens': first_block_tokens[0],
        'context_tokens': visible.shape[1], 'future_tokens': future.shape[1],
        'context_feature_dim': z.shape[-1], 'prediction_dim': predicted.shape[-1],
        'patch_kernel': list(convolution.kernel_size), 'patch_stride': list(convolution.stride)}


@torch.inference_mode()
def teacher_future(teacher, rgb, target_context='full_clip'):
    device = next(teacher.parameters()).device
    if target_context == 'neutral_history':
        rgb = rgb.copy()
        rgb[:PREFIX] = 0
    x = normalize_rgb(rgb, device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features = teacher(x)
    features = F.layer_norm(features.float(), (1664,))
    _, future = make_masks(device=device)
    return features[:, future[0]].cpu()


def future_union_weights(mask_a, mask_b):
    union = np.logical_or(mask_a, mask_b).astype(np.float32)
    pooled = F.avg_pool3d(torch.from_numpy(union)[None, None], (2, 16, 16), (2, 16, 16)).flatten()
    return pooled[PREFIX // TUBELET * (RESOLUTION // PATCH) ** 2:]


def score_tokens(pred, target, weights):
    if pred.shape != target.shape or pred.shape[-1] != 1664:
        raise ValueError(f'scores must be computed in the same teacher space, got {pred.shape}, {target.shape}')
    mae = (pred.float() - target.float()).abs().mean(-1).flatten()
    cosine = 1 - F.cosine_similarity(pred.float(), target.float(), dim=-1).flatten()
    if weights.sum() <= 0:
        raise ValueError('the joint target scoring region is empty')
    return {'global_l1': float(mae.mean()), 'object_union_l1': float((mae * weights).sum() / weights.sum()),
            'global_cosine': float(cosine.mean()), 'object_union_cosine': float((cosine * weights).sum() / weights.sum())}
