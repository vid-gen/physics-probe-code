"""Shared Encoder base: geometry, frame preparation, hook-based per-layer capture (plan §2, §4)."""
from __future__ import annotations

import copy
import gc
import math
import time
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .registry import CKPTS

LayerCallback = Callable[[int, torch.Tensor], None]


def geometry_for(spec: dict, input_res: int | None) -> dict:
    """Map a requested side to (content, encoded, pad, grid).

    input_res = side the caller wants the *content* at (e.g. 256, 384). Rules:
      * VideoPrism (patch 18): content resized to input_res, then zero-padded (RGB01 value 0) centrally to the next
        multiple of 18 (384 -> 396, pad 6 each edge; Genesis protocol). input_res already a multiple of 18 -> no pad.
      * Qwen3-VL: resized to the next multiple of 32 (patch 16 x spatial merge 2).
      * others: resized to the next multiple of the patch (patch 14: 384 -> 392, 256 -> 266; patch 16: unchanged).
    Default input_res = spec['content_res'] (VideoPrism 384) or spec['input_res'] (384; VideoMAEv2-g 392).
    """
    r = int(input_res or spec.get('content_res') or spec['input_res'])
    p = spec['patch']
    if spec['family'] == 'videoprism':
        enc = math.ceil(r / p) * p
        content = r
    else:
        mult = p * spec.get('merge', 1)
        enc = math.ceil(r / mult) * mult
        content = enc
    pad = enc - content
    return dict(requested=r, content=content, encoded=enc, pad=(pad // 2, pad - pad // 2),
                grid=(enc // p, enc // p))


class Encoder:
    """Frozen video encoder. Subclasses implement _load() and _forward(x01, geo, image_mode, capture).

    forward_layers(frames_uint8 (T,H,W,3), layers=None, input_res=None, on_layer=None)
      -> list of per-layer token grids (T', h, w, D) (model output dtype, on device), in the order of `layers`
         (0-based indices into spec['layer_names']; None = all). With on_layer(idx, grid) given, grids are streamed
         to the callback instead and [] is returned.
    T == 1 selects the model's single-image protocol (see spec['image_mode']); otherwise T must be a multiple of the
    tubelet. H == W required (the caller letterboxes); frames are resized to the geometry's content side
    (bilinear, antialias, align_corners=False on [0,1] float32, as Genesis prepare) only if H != content.
    """

    def __init__(self, ckpt_id: str, device='cuda', dtype=torch.bfloat16):
        self.ckpt_id = ckpt_id
        self.static = copy.deepcopy(CKPTS[ckpt_id])
        self.device = torch.device(device)
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(dtype)
        self.dtype = dtype
        if dtype == torch.float32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        t0 = time.time()
        self.load_info: dict = {}
        self._load()
        self.load_seconds = round(time.time() - t0, 2)
        self.spec = self._make_spec()

    def _make_spec(self) -> dict:
        s = self.static
        geo = self.geometry(None)
        return dict(ckpt_id=self.ckpt_id, family=s['family'], n_layers=s['n_layers'], dim=s['dim'],
                    patch=s['patch'], tubelet=s['tubelet'], input_res=geo['encoded'], content_res=geo['content'],
                    grid=list(geo['grid']), env=s['env'], layer_names=self.layer_names(),
                    native_frames=s.get('native_frames'), native_res=s.get('native_res'),
                    dtype=str(self.dtype).replace('torch.', ''),
                    precision=('bf16 weights + bf16 autocast' if self.dtype == torch.bfloat16
                               else 'fp32 weights, autocast off, TF32 off'),
                    hook=self.hook_desc(), normalization=self.norm_desc(), image_mode=self.image_mode_desc(),
                    weights=s['weights'], source=s['source'], load_info=self.load_info)

    def layer_names(self) -> list[str]:
        return [f'blocks.{i}' for i in range(self.static['n_layers'])]

    def hook_desc(self) -> str:
        return 'block forward output (residual stream, before final norm)'

    def norm_desc(self) -> str:
        return 'ImageNet mean/std in fp32 on RGB [0,1]'

    def image_mode_desc(self) -> str:
        return 'T==1: image repeated 16x (8 temporal token slices returned; caller may average)'

    def geometry(self, input_res: int | None) -> dict:
        return geometry_for(self.static, input_res)

    def t_out(self, t: int) -> int:
        """Number of temporal token slices for a T-frame input."""
        if t == 1:
            return self._image_t_out()
        return t // self.static['tubelet']

    def _image_t_out(self) -> int:
        return 8

    def prepare(self, frames, geo: dict) -> torch.Tensor:
        """uint8 (T,H,W,3) numpy/torch -> float32 (T,3,E,E) in [0,1] on device (resized, padded)."""
        if isinstance(frames, np.ndarray):
            if frames.dtype != np.uint8:
                raise ValueError('frames must be uint8')
            x = torch.from_numpy(np.ascontiguousarray(frames))
        elif torch.is_tensor(frames):
            if frames.dtype != torch.uint8:
                raise ValueError('frames must be uint8')
            x = frames
        else:
            raise TypeError(type(frames))
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f'expected (T,H,W,3), got {tuple(x.shape)}')
        t, h, w, _ = x.shape
        if h != w:
            raise ValueError(f'non-square frames {h}x{w}: letterbox/crop before calling the encoder')
        if t != 1 and t % self.static['tubelet']:
            raise ValueError(f'T={t} must be 1 or a multiple of tubelet {self.static["tubelet"]}')
        x = x.to(self.device).permute(0, 3, 1, 2).float().div_(255)
        c = geo['content']
        if h != c:
            x = F.interpolate(x, size=(c, c), mode='bilinear', align_corners=False, antialias=True)
        a, b = geo['pad']
        if a or b:
            x = F.pad(x, (a, b, a, b), value=0.0)
        return x

    @torch.inference_mode()
    def forward_layers(self, frames, layers: Sequence[int] | None = None, input_res: int | None = None,
                       on_layer: LayerCallback | None = None):
        n = self.static['n_layers']
        sel = list(range(n)) if layers is None else [int(i) for i in layers]
        if any(i < 0 or i >= n for i in sel):
            raise ValueError(f'layer index out of range 0..{n - 1}: {sel}')
        geo = self.geometry(input_res)
        x01 = self.prepare(frames, geo)
        t_in = x01.shape[0]
        expect = (self.t_out(t_in), geo['grid'][0], geo['grid'][1], self.static['dim'])
        want = set(sel)
        out: dict[int, torch.Tensor] = {}

        def capture(i: int, grid: torch.Tensor):
            if i not in want:
                return
            if tuple(grid.shape) != expect:
                raise RuntimeError(f'{self.ckpt_id} layer {i}: grid {tuple(grid.shape)} != {expect}')
            if on_layer is not None:
                on_layer(i, grid)
            else:
                out[i] = grid

        self._forward(x01, geo, t_in == 1, capture, max(sel))
        if on_layer is not None:
            return []
        missing = [i for i in sel if i not in out]
        if missing:
            raise RuntimeError(f'layers not captured: {missing}')
        return [out[i] for i in sel]

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    def _load(self):
        raise NotImplementedError

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        raise NotImplementedError

    def close(self):
        for k in list(vars(self)):
            if k not in ('ckpt_id', 'static', 'device', 'dtype', 'spec', 'load_info', 'load_seconds'):
                delattr(self, k)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
