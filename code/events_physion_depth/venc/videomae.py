"""VideoMAEv2 adapter: official models/modeling_finetune.py ($VIDEOMAEV2_REPO/models/modeling_finetune.py, commit 29eab1e, file sha256
d132c973... = the Genesis protocol copy) + fixed position-table interpolation (Genesis
feature-extraction core (extract.py, position_adapter.py)).

  * model built at its native 16 frames x 224 (sinusoid table 8 x (224/p)^2), strict load of checkpoint['module']
    (all params incl. unused head), then pos_embed replaced by the table interpolated from the native 16x224 table:
    per time slice spatial bicubic (align_corners=False) to the encoded grid, then per position/channel linear
    (align_corners=False) in time to T/2. Generalised from Genesis adapt_position to patch 14 and any (T, side);
    identical to it for patch 16 (checked in tests).
  * ImageNet mean/std in fp32; weights bf16 + autocast bf16; hooks on encoder.blocks[i] output (pre fc_norm),
    tokens frame-major (T/2, H/p, W/p, D) as in the Conv3d tubelet patch embed.
  * attention: default 'sdpa' = official Attention math (same qkv/q_bias/v_bias/scale) through
    F.scaled_dot_product_attention; the official explicit softmax(q k^T) materialises N^2 x heads (39 GiB peak for
    B at 64 frames, OOM for g). env VENC_VIDEOMAE_ATTN=official restores the untouched official forward.
    Difference was measured with an internal self-test (max deviation small, see README).
  * T == 1: image repeated 16x (native clip length) -> 8 slices (V-JEPA 2-g image rule).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from functools import lru_cache

import torch
import torch.nn.functional as F

from .common import Encoder
from .registry import IMAGENET_MEAN, IMAGENET_STD, VENC_DIR

FT_PATH = Path(os.environ.get('VIDEOMAEV2_REPO', 'VideoMAEv2')) / 'models' / 'modeling_finetune.py'
IMAGE_REPEAT = 16


class _Stop(Exception):
    pass


@lru_cache(maxsize=1)
def official_module():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('venc_videomaev2_modeling_finetune', FT_PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def adapt_position(position: torch.Tensor, frames: int, size: int, patch: int, base_t: int = 8,
                   base_s: int = 14) -> torch.Tensor:
    """Genesis position_adapter.adapt_position generalised to patch p and native grid base_t x base_s x base_s."""
    assert position.shape[:2] == (1, base_t * base_s * base_s)
    assert frames % 2 == 0 and size % patch == 0
    new_s, new_t = size // patch, frames // 2
    if (new_t, new_s) == (base_t, base_s):
        return position.clone()
    width = position.shape[-1]
    x = position.float().reshape(base_t, base_s, base_s, width).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(new_s, new_s), mode='bicubic', align_corners=False)
    x = x.permute(0, 2, 3, 1).reshape(1, base_t, new_s, new_s, width)
    x = x.permute(0, 2, 3, 4, 1).reshape(-1, width, base_t)
    x = F.interpolate(x, size=new_t, mode='linear', align_corners=False)
    x = x.reshape(1, new_s, new_s, width, new_t).permute(0, 4, 1, 2, 3).flatten(1, 3)
    assert x.shape == (1, new_t * new_s * new_s, width) and torch.isfinite(x).all()
    return x


def _sdpa_forward(self, x):
    """Official Attention.forward with the attention product computed by SDPA (identical math)."""
    B, N, C = x.shape
    qkv_bias = None
    if self.q_bias is not None:
        qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
    qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
    qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
    x = x.transpose(1, 2).reshape(B, N, -1)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class VideoMAEv2(Encoder):
    def _load(self):
        from .vjepa import empty_parameters
        s = self.static
        m = official_module()
        with empty_parameters():
            enc = getattr(m, s['arch'])(img_size=224, all_frames=16, tubelet_size=2, num_classes=710,
                                        use_mean_pooling=True)
        payload = torch.load(s['weights'], map_location='cpu', weights_only=True, mmap=True)
        top = sorted(payload.keys())
        key = 'module' if 'module' in payload else 'model'
        res = enc.load_state_dict(payload[key], strict=True, assign=True)
        del payload
        self.base_t, self.base_s = 8, 224 // s['patch']
        self.table0 = enc.pos_embed.detach().clone().float()
        assert self.table0.shape == (1, self.base_t * self.base_s ** 2, s['dim'])
        assert len(enc.blocks) == s['n_layers'] and enc.embed_dim == s['dim']
        assert tuple(enc.patch_embed.proj.kernel_size) == (2, s['patch'], s['patch'])
        enc.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        self.attn_impl = os.environ.get('VENC_VIDEOMAE_ATTN', 'sdpa')
        assert self.attn_impl in ('sdpa', 'official')
        if self.attn_impl == 'sdpa':
            for b in enc.blocks:
                assert type(b.attn).__name__ == 'Attention' and not b.attn.training
                b.attn.forward = types.MethodType(_sdpa_forward, b.attn)
        self.encoder = enc
        self._tables = {}
        self.load_info = dict(loader=f'official modeling_finetune.{s["arch"]}(img 224, 16 frames, 710 classes)',
                              checkpoint_key=key, top_keys=top, missing=list(res.missing_keys),
                              unexpected=list(res.unexpected_keys),
                              attn_impl=self.attn_impl,
                              pos='native sinusoid 8x{0}x{0} -> spatial bicubic, temporal linear'.format(self.base_s))

    def hook_desc(self):
        return 'encoder.blocks[i] forward output (before fc_norm / mean pooling)'

    def image_mode_desc(self):
        return 'T==1: image repeated 16x (8 temporal token slices returned; caller may average)'

    def _table(self, frames, size):
        k = (frames, size)
        if k not in self._tables:
            self._tables[k] = adapt_position(self.table0, frames, size, self.static['patch'], self.base_t, self.base_s)
        return self._tables[k]

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        x = (x01 - mean) / std
        if image_mode:
            x = x.expand(IMAGE_REPEAT, -1, -1, -1)
        x = x.permute(1, 0, 2, 3)[None]
        t, side = x.shape[2], geo['encoded']
        enc = self.encoder
        enc.pos_embed = self._table(t, side)
        enc.patch_embed.img_size = (side, side)
        enc.patch_embed.num_patches = (t // 2) * geo['grid'][0] * geo['grid'][1]
        t_out, (gh, gw), d = t // 2, geo['grid'], self.static['dim']

        def make(i):
            def hook(_m, _i, o):
                z = o[0] if isinstance(o, (tuple, list)) else o
                capture(i, z[0].reshape(t_out, gh, gw, d))
                if i == last_layer:
                    raise _Stop
            return hook

        handles = [b.register_forward_hook(make(i)) for i, b in enumerate(enc.blocks)]
        try:
            with self._autocast():
                enc.forward_features(x)
        except _Stop:
            pass
        finally:
            for h in handles:
                h.remove()
