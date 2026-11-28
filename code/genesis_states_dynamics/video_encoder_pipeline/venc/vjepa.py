"""V-JEPA 2 (HF VJEPA2Model) and V-JEPA 2.1 (official repo app/vjepa_2_1) adapters.

Same rules as the old IntPhys/SSv2 pipeline (CO/src/mass_probe/intphys/frame_io.py VJEPAEncoder,
ssv2_collision_probe/code/extract/vjepa_adapter.py, both built on CO/scripts/genesis/the pipeline/vjepa_genesis.py):
  * ImageNet mean/std in fp32 on [0,1] RGB; weights .to(bf16) + torch.autocast(bf16) (dtype=bf16 default);
  * all real frames, no placeholder/masks; layer i = forward output[0] of block i (0-based, 'blocks.i'),
    residual stream before the final norm; tokens are frame-major -> reshape (T/2, H/16, W/16, D).
  * HF: embeddings(x[B,T,C,H,W]) then `layer(h, position_mask=None)[0]` per layer (as frame_io.py L203-206).
    HF RoPE derives (frame,row,col) from the config grid (crop/patch); when the encoded grid differs from the
    config grid (e.g. -256 checkpoints at 384) get_position_ids is replaced by the repo true-grid rule (same patch
    as CO/src/mass_probe/features/vjepa_adapter.py `_true_grid_position_ids`); unpatched when grids match, so the
    vjepa2_vitg_384 path is the old code path.
  * 2.1: constructor kwargs = Genesis native core construct_encoder (img 384, num_frames 64, tubelet 2, rope,
    interpolate_rope, modality_embedding, n_output_distillation=1), strict load with assign; checkpoint key
    ema_encoder (B/L distilled students) or target_encoder (g/G), keys stripped of module./backbone.
  * T == 1 (image protocol, old spins adapter): HF -> image repeated 16x (8 slices returned); 2.1 -> native image
    tokenizer (patch_embed_img + img_mod_embed), 1 slice.
"""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import torch

from .common import Encoder
from .registry import IMAGENET_MEAN, IMAGENET_STD, VJEPA_REPO, VJEPA_REPO_COMMIT

IMAGE_REPEAT = 16


class _Stop(Exception):
    pass


@contextmanager
def empty_parameters():
    """Copy of Genesis native core empty_parameters: register parameters on meta, then strict+assign load."""
    register = torch.nn.Module.register_parameter

    def on_register(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to('meta'), requires_grad=parameter.requires_grad)
        register(module, name, parameter)

    torch.nn.Module.register_parameter = on_register
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _true_grid_position_ids(self, x, masks=None):
    if masks is not None:
        raise NotImplementedError('masked forward not used')
    t, h, w = self._venc_true_grid
    ids = torch.arange(x.size(1), device=x.device)
    if t * h * w != x.size(1):
        raise RuntimeError(f'token count {x.size(1)} != grid {t}x{h}x{w}')
    tpf = h * w
    frame_ids = ids // tpf
    rem = ids - tpf * frame_ids
    height_ids = rem // w
    width_ids = rem - w * height_ids
    return frame_ids, height_ids, width_ids


class _VJEPABase(Encoder):
    def _norm(self, x01):
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        return (x01 - mean) / std

    def _hooks(self, blocks, geo, t_out, capture, last_layer):
        gh, gw = geo['grid']
        d = self.static['dim']
        handles = []

        def make(i):
            def hook(_m, _inp, output):
                z = output[0] if isinstance(output, (tuple, list)) else output
                if z.shape[0] != 1 or z.shape[1] != t_out * gh * gw:
                    raise RuntimeError(f'block {i}: tokens {tuple(z.shape)}')
                capture(i, z[0].reshape(t_out, gh, gw, d))
                if i == last_layer:
                    raise _Stop
            return hook

        for i, b in enumerate(blocks):
            handles.append(b.register_forward_hook(make(i)))
        return handles


class VJEPA2HF(_VJEPABase):
    def _load(self):
        from transformers import VJEPA2Model
        s = self.static
        model, info = VJEPA2Model.from_pretrained(s['weights'], dtype=torch.float32, attn_implementation='sdpa',
                                                  output_loading_info=True)
        bad = {k: v for k, v in info.items() if k in ('missing_keys', 'unexpected_keys', 'mismatched_keys') and v}
        if bad:
            raise RuntimeError(f'HF load mismatch: {bad}')
        cfg = model.config
        assert cfg.patch_size == 16 and cfg.tubelet_size == 2 and cfg.crop_size == s['native_res']
        assert cfg.num_hidden_layers == s['n_layers'] and cfg.hidden_size == s['dim']
        self.config_grid = cfg.crop_size // cfg.patch_size
        self.hf_model = model
        self.encoder = model.encoder
        self.encoder.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        self.blocks = self.encoder.layer
        self.attn = [blk.attention for blk in self.blocks]
        self._orig_pos = [m.get_position_ids for m in self.attn]
        self.load_info = dict(loader='transformers VJEPA2Model.from_pretrained', config_grid=self.config_grid,
                              rope='HF config-grid ids; replaced by repo true-grid ids when grid != config grid')

    def _set_rope(self, t, gh, gw):
        patched = (gh, gw) != (self.config_grid, self.config_grid)
        for m, orig in zip(self.attn, self._orig_pos):
            if patched:
                m._venc_true_grid = (t, gh, gw)
                m.get_position_ids = types.MethodType(_true_grid_position_ids, m)
            else:
                m.get_position_ids = orig
        return patched

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        x = self._norm(x01)
        if image_mode:
            x = x.expand(IMAGE_REPEAT, -1, -1, -1)
        t_out = x.shape[0] // 2
        gh, gw = geo['grid']
        self.last_rope_patched = self._set_rope(t_out, gh, gw)
        handles = self._hooks(self.blocks, geo, t_out, capture, last_layer)
        try:
            with self._autocast():
                h = self.encoder.embeddings(x[None].contiguous())
                for layer in self.blocks:
                    h = layer(h, position_mask=None)[0]
        except _Stop:
            pass
        finally:
            for hd in handles:
                hd.remove()


class VJEPA21(_VJEPABase):
    def _load(self):
        s = self.static
        sys.dont_write_bytecode = True
        if str(VJEPA_REPO) not in sys.path:
            sys.path.insert(0, str(VJEPA_REPO))
        from app.vjepa_2_1.models import vision_transformer as vit21
        with empty_parameters():
            enc = getattr(vit21, s['arch'])(
                img_size=(384, 384), patch_size=16, num_frames=64, tubelet_size=2, use_rope=True, use_sdpa=True,
                use_silu=False, wide_silu=True, uniform_power=False, img_temporal_dim_size=1, interpolate_rope=True,
                modality_embedding=True, n_output_distillation=1)
        payload = torch.load(s['weights'], map_location='cpu', weights_only=True, mmap=True)
        top = sorted(payload.keys())
        raw = payload[s['checkpoint_key']]
        clean = {k.replace('module.', '').replace('backbone.', ''): v for k, v in raw.items()}
        res = enc.load_state_dict(clean, strict=True, assign=True)
        del payload, raw, clean
        assert tuple(enc.patch_embed.proj.kernel_size) == (2, 16, 16)
        assert enc.handle_nonsquare_inputs and enc.use_rope and enc.blocks[0].attn.interpolate_rope
        assert len(enc.blocks) == s['n_layers'] and enc.embed_dim == s['dim']
        enc.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        self.encoder, self.blocks = enc, enc.blocks
        self.load_info = dict(loader=f'repo app/vjepa_2_1 {s["arch"]} @{VJEPA_REPO_COMMIT[:7]}',
                              checkpoint_key=s['checkpoint_key'], top_keys=top,
                              missing=list(res.missing_keys), unexpected=list(res.unexpected_keys))

    def image_mode_desc(self):
        return 'T==1: native image tokenizer (patch_embed_img + img_mod_embed), 1 temporal slice'

    def _image_t_out(self):
        return 1

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        x = self._norm(x01).permute(1, 0, 2, 3)[None]
        t_out = 1 if image_mode else x.shape[2] // 2
        handles = self._hooks(self.blocks, geo, t_out, capture, last_layer)
        try:
            with self._autocast():
                self.encoder(x, masks=None)
        except _Stop:
            pass
        finally:
            for hd in handles:
                hd.remove()
