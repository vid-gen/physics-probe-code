"""v2_fair single-image adapter for the frozen video encoders (paper_runs_20261105, video_encoders_single_image).

Used through 00_extract.py's ``--model venc_v2f:<name>`` hook (module exports SPECS + build); no frozen file changed.

Backbone = release_video_encoders/code/venc (same loaders / weights / precision as all video experiments:
bf16 weights + bf16 autocast).  Single image = each model's venc image protocol (same as the spins single-frame row,
exp_spins/backends.BatchedImage):
  vjepa21    : native image tokenizer (patch_embed_img + img_mod_embed), input (B,3,1,H,W), 1 temporal slice
  videomaev2 : image repeated 16x -> 8 temporal slices -> mean over slices
  qwen3vl    : official image path (frame duplicated to temporal_patch_size 2), tokens before the merger, 1 slice
  videoprism : T=1 (official temporal table resized to 1); one call per image (JAX)
The [0,1] float image from v2_fair's loader is fed directly (no uint8 re-quantisation).
Layers: v2_fair image-encoder candidates {ceil(L/4), ceil(L/2), ceil(3L/4), L} (1-based block outputs, residual stream
before the final norm, = venc hook).  Sides: chosen so that the token grid is 16x16 for mass136 and 32x32 for
material, the same grids as DINOv3-L (patch16 256/512; VideoMAEv2-g p14 224/448 = its native 224; VideoPrism p18
288/576 = its native 288).  No CLS / global token -> mass reps target_mask + mean, material meanpool + mean.
"""
from __future__ import annotations
import os

import sys
from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import ModelSpec, candidate_layers, layer_key

VE_CODE = os.path.join(os.environ.get("PROBE_REPO", ""), "venc_code")

_V = {
    "vjepa21_vitb": ("vjepa21_vitb", 12, 16, 256, 512, 86, 32, 16),
    "vjepa21_vitl": ("vjepa21_vitl", 24, 16, 256, 512, 304, 32, 16),
    "vjepa21_vitg": ("vjepa21_vitg", 40, 16, 256, 512, 1012, 16, 8),
    "vjepa21_vitG": ("vjepa21_vitG", 48, 16, 256, 512, 1844, 16, 8),
    "videomaev2_g": ("videomaev2_g", 40, 14, 224, 448, 1012, 8, 4),
    "videoprism_l": ("videoprism_l", 28, 18, 288, 576, 354, 1, 1),
    "qwen3vl_8b_vis": ("qwen3vl_8b_vis", 27, 16, 256, 512, 576, 16, 8),
}

SPECS: Dict[str, ModelSpec] = {
    name: ModelSpec(
        name=name, family="venc_" + ck.split("_")[0], input_side=ms, material_side=mt,
        positions=tuple(layer_key(l) for l in candidate_layers(L)), noise_grid=None,
        precision="venc bf16 weights + bf16 autocast (same as video experiments); tokens cast to fp32 before pooling",
        weights_dir=ck, env=("videoprism_jax" if ck.startswith("videoprism") else "vjepa_probe"),
        resize="tv_bilinear_aa", batch_size=bm, batch_size_material=bmat, model_dtype="bfloat16",
        autocast_dtype="bfloat16",
        extra={"num_layers": L, "patch_size": p, "approx_params_m": pm, "venc_ckpt": ck,
               "exclude_from_invalid_union": True,
               "image_protocol": "venc T==1 image protocol (see module doc)", "role": "paper_runs_20261105 video_encoders_single_image"},
    )
    for name, (ck, L, p, ms, mt, pm, bm, bmat) in _V.items()
}


class _Stop(Exception):
    pass


class VencImageExtractor:
    def __init__(self, spec: ModelSpec, device: str):
        if VE_CODE not in sys.path:
            sys.path.insert(0, VE_CODE)
        from venc import load_encoder

        self.spec = spec
        self.ck = spec.extra["venc_ckpt"]
        self.enc = load_encoder(self.ck, device=device, dtype=torch.bfloat16)
        self.family = self.enc.static["family"]
        self.layers = [int(p[1:]) for p in spec.positions]
        self.idx = [l - 1 for l in self.layers]
        self.dim = int(self.enc.static["dim"])
        self.patch = int(self.enc.static["patch"])
        if int(self.enc.static["n_layers"]) != int(spec.extra["num_layers"]):
            raise RuntimeError("n_layers mismatch")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.zeros(1, device=self.device)
        self.last_globals: Dict[str, torch.Tensor] = {}

    def _hooks(self, blocks, out, n, t_out, gh, gw):
        want, last, d = set(self.idx), max(self.idx), self.dim
        hs = []

        def make(i):
            def hook(_m, _i, o):
                z = o[0] if isinstance(o, (tuple, list)) else o
                if tuple(z.shape) != (n, t_out * gh * gw, d):
                    raise RuntimeError(f"block {i}: tokens {tuple(z.shape)} != {(n, t_out * gh * gw, d)}")
                if i in want:
                    out[i] = z.reshape(n, t_out, gh, gw, d).float().mean(1)
                if i == last:
                    raise _Stop
            return hook

        for i, blk in enumerate(blocks):
            if i <= last:
                hs.append(blk.register_forward_hook(make(i)))
        return hs

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if sigma not in (None, 0, 0.0):
            raise ValueError("video encoders are noise-free here")
        enc, fam = self.enc, self.family
        x01 = x.to(self.device, torch.float32)
        n, _, S, S2 = x01.shape
        if S != S2 or S % self.patch:
            raise ValueError(f"bad input {tuple(x01.shape)}")
        gh = gw = S // self.patch
        out: Dict[int, torch.Tensor] = {}
        if fam == "vjepa21":
            xx = enc._norm(x01)[:, :, None]
            hs = self._hooks(enc.blocks, out, n, 1, gh, gw)
            try:
                with enc._autocast():
                    enc.encoder(xx, masks=None)
            except _Stop:
                pass
            finally:
                for h in hs:
                    h.remove()
        elif fam == "videomaev2":
            from venc.registry import IMAGENET_MEAN, IMAGENET_STD

            mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
            xx = ((x01 - mean) / std)[:, :, None].expand(n, 3, 16, S, S)
            m = enc.encoder
            m.pos_embed = enc._table(16, S)
            m.patch_embed.img_size = (S, S)
            m.patch_embed.num_patches = 8 * gh * gw
            hs = self._hooks(m.blocks, out, n, 8, gh, gw)
            try:
                with enc._autocast():
                    m.forward_features(xx)
            except _Stop:
                pass
            finally:
                for h in hs:
                    h.remove()
        elif fam == "qwen3vl":
            geo = enc.geometry(S)
            if geo["encoded"] != S or geo["content"] != S:
                raise RuntimeError(f"qwen geometry {geo}")
            acc_q: Dict[int, list] = {i: [] for i in self.idx}
            for b in range(n):
                got: Dict[int, torch.Tensor] = {}

                def cap(i, g):
                    got[i] = g

                enc._forward(x01[b:b + 1], geo, True, cap, max(self.idx))
                for i in self.idx:
                    if tuple(got[i].shape) != (1, gh, gw, self.dim):
                        raise RuntimeError(f"qwen layer {i}: {tuple(got[i].shape)}")
                    acc_q[i].append(got[i][0].float())
            for i in self.idx:
                out[i] = torch.stack(acc_q[i])
        elif fam == "videoprism":
            geo = enc.geometry(S)
            if geo["encoded"] != S or geo["pad"] != (0, 0):
                raise RuntimeError(f"videoprism geometry {geo}")
            acc: Dict[int, list] = {i: [] for i in self.idx}
            for b in range(n):
                got = {}

                def cap(i, g):
                    got[i] = g

                enc._forward(x01[b:b + 1], geo, True, cap, max(self.idx))
                for i in self.idx:
                    acc[i].append(got[i].to(self.device, torch.float32).mean(0))
            for i in self.idx:
                out[i] = torch.stack(acc[i])
        else:
            raise ValueError(fam)
        return {layer_key(l): out[l - 1] for l in self.layers}

    def describe(self):
        s = dict(self.enc.spec)
        s.pop("layer_names", None)
        return {"backend": "venc", "venc_spec": s, "positions": list(self.spec.positions), "family": self.family}


def build(spec: ModelSpec, device: str) -> VencImageExtractor:
    return VencImageExtractor(spec, device)
