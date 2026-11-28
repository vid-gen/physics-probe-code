"""Qwen3-VL vision tower adapter (transformers Qwen3VLVisionModel; Genesis physics_qwen3vl_20261001/qvl_extract.py).

  * vision_only.safetensors (model.visual.* fetched by HTTP Range, prefix stripped) loaded strict into
    Qwen3VLVisionModel(Qwen3VLVisionConfig(**config['vision_config'])), sdpa, weights bf16 + autocast bf16.
  * official patch packing (video processor with do_resize/do_rescale off == manual packing, verified in tests):
    normalise (x - mean)/std with the processor mean/std (0.5/0.5), pack into (t/2, 2x2 merge groups, 2, 16, 16).
  * layer i = model.blocks[i] output (N, D) before the merger; tokens are in 2x2-merge-group order and are
    reordered here to raster (T/2, H/16, W/16, D). Attention is per temporal group (cu_seqlens per t).
  * T == 1: frame duplicated to the temporal patch (2), as the official image path -> 1 slice.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .common import Encoder


class _Stop(Exception):
    pass


class Qwen3VLVision(Encoder):
    def _load(self):
        from safetensors.torch import load_file
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        d = Path(self.static['weights'])
        cfg_all = json.loads((d / 'config.json').read_text())
        config = Qwen3VLVisionConfig(**cfg_all['vision_config'])
        config._attn_implementation = 'sdpa'
        model = Qwen3VLVisionModel(config)
        res = model.load_state_dict(load_file(str(d / 'vision_only.safetensors')), strict=True)
        assert not res.missing_keys and not res.unexpected_keys
        model.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        vp = json.loads((d / 'video_preprocessor_config.json').read_text())
        self.mean = tuple(vp.get('image_mean', [0.5] * 3))
        self.std = tuple(vp.get('image_std', [0.5] * 3))
        self.tps = int(config.temporal_patch_size)
        self.ps = int(config.patch_size)
        self.merge = int(config.spatial_merge_size)
        assert (self.tps, self.ps, self.merge) == (2, 16, 2)
        assert len(model.blocks) == self.static['n_layers'] and config.hidden_size == self.static['dim']
        self.model = model
        self.load_info = dict(loader='Qwen3VLVisionModel strict', vision_config={k: cfg_all['vision_config'][k] for k in
                              ('depth', 'hidden_size', 'patch_size', 'spatial_merge_size', 'temporal_patch_size',
                               'num_position_embeddings', 'deepstack_visual_indexes') if k in cfg_all['vision_config']},
                              mean=self.mean, std=self.std)

    def norm_desc(self):
        return f'processor mean/std {self.mean}/{self.std} on RGB [0,1]; official 2x2-merge patch packing'

    def hook_desc(self):
        return 'model.blocks[i] output (before merger), reordered from merge-group to raster order'

    def image_mode_desc(self):
        return 'T==1: frame duplicated to temporal_patch_size 2 (official image path), 1 temporal slice'

    def _image_t_out(self):
        return 1

    def pack(self, x01: torch.Tensor):
        """(T,3,H,W) [0,1] -> (pixels (N, 3*2*16*16), grid_thw (1,3)). Same layout as Qwen3VLVideoProcessor."""
        t, c, h, w = x01.shape
        mean = torch.tensor(self.mean, device=x01.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=x01.device).view(1, 3, 1, 1)
        x = (x01 - mean) / std
        gt, gh, gw = t // self.tps, h // self.ps, w // self.ps
        m, p = self.merge, self.ps
        x = x.reshape(gt, self.tps, c, gh // m, m, p, gw // m, m, p)
        x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gt * gh * gw, c * self.tps * p * p)
        return x, torch.tensor([[gt, gh, gw]], device=x01.device)

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        if image_mode:
            x01 = x01.expand(self.tps, -1, -1, -1)
        pixels, grid = self.pack(x01)
        gt, gh, gw = (int(v) for v in grid[0])
        m, d = self.merge, self.static['dim']

        def make(i):
            def hook(_mod, _inp, out):
                z = out[0] if isinstance(out, (tuple, list)) else out
                if tuple(z.shape) != (gt * gh * gw, d):
                    raise RuntimeError(f'block {i}: {tuple(z.shape)}')
                g = z.reshape(gt, gh // m, gw // m, m, m, d).permute(0, 1, 3, 2, 4, 5).reshape(gt, gh, gw, d)
                capture(i, g)
                if i == last_layer:
                    raise _Stop
            return hook

        handles = [b.register_forward_hook(make(i)) for i, b in enumerate(self.model.blocks)]
        try:
            with self._autocast():
                self.model(pixels, grid_thw=grid)
        except _Stop:
            pass
        finally:
            for h in handles:
                h.remove()
