"""random_init_controls random-initialisation controls for the v2_fair single-image boards (paper_runs_20261105).

Same architecture, input geometry, precision, layers and pooling as the trained rows; only the weights are replaced
by the architecture's own constructor initialisation drawn with torch.manual_seed(0):
  dinov3_vitl16_rand : transformers AutoModel.from_config(<DINOv3-L config>) (HF _init_weights), fp32, bf16 autocast
  vjepa21_vitl_rand  : V-JEPA 2.1 repo vit_large(...) constructor init (trunc_normal std 0.02 + _rescale_blocks), bf16
  vggt_1b_rand       : vggt Aggregator(img_size=518, patch_size=14, embed_dim=1024) constructor init, fp32
"""
from __future__ import annotations

import dataclasses
from typing import Dict

import torch

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models import dinov3 as D3
from mass_probe.v2_fair.models import vggt as VG
import venc_v2f as VV

SEED = 0


def _spec(base: ModelSpec, name: str) -> ModelSpec:
    e = dict(base.extra)
    e.update({"random_init": True, "random_init_seed": SEED, "trained_row": base.name,
              "exclude_from_invalid_union": True, "role": "paper_runs_20261105 random_init_controls random-init control"})
    return dataclasses.replace(base, name=name, extra=e)


SPECS: Dict[str, ModelSpec] = {
    "dinov3_vitl16_rand": _spec(D3.SPECS["dinov3_vitl16"], "dinov3_vitl16_rand"),
    "vjepa21_vitl_rand": _spec(VV.SPECS["vjepa21_vitl"], "vjepa21_vitl_rand"),
    "vggt_1b_rand": _spec(VG.SPECS["vggt_1b"], "vggt_1b_rand"),
}


def _check_changed(old: Dict[str, torch.Tensor], model: torch.nn.Module, what: str) -> int:
    n_same = 0
    for k, v in model.state_dict().items():
        if k in old and v.dtype.is_floating_point and v.numel() > 8 and torch.equal(old[k].to(v.device, v.dtype), v):
            n_same += 1
    print(f"[randinit] {what}: {n_same} float tensors (>8 elems) identical to the pretrained ones "
          f"(expected only constant-initialised ones, e.g. LayerNorm/bias)", flush=True)
    return n_same


def build(spec: ModelSpec, device: str):
    base_name = spec.extra["trained_row"]
    if base_name == "dinov3_vitl16":
        from transformers import AutoModel

        ex = D3.Dinov3Extractor(dataclasses.replace(spec, name=base_name), device)
        old = {k: v.detach().cpu().clone() for k, v in ex.fx.model.state_dict().items()}
        torch.manual_seed(SEED)
        m = AutoModel.from_config(ex.fx.model.config, torch_dtype=torch.float32)
        m.eval().requires_grad_(False)
        m = m.to(ex.fx.device)
        ex.fx.model = m
        ex.fx.final_norm = m.norm
        _check_changed(old, m, spec.name)
        ex.spec = spec
        return ex
    if base_name == "vjepa21_vitl":
        import sys

        ex = VV.VencImageExtractor(dataclasses.replace(spec, name=base_name), device)
        from venc.registry import VJEPA_REPO

        if str(VJEPA_REPO) not in sys.path:
            sys.path.insert(0, str(VJEPA_REPO))
        from app.vjepa_2_1.models import vision_transformer as vit21

        old = {k: v.detach().cpu().clone() for k, v in ex.enc.encoder.state_dict().items()}
        torch.manual_seed(SEED)
        enc = vit21.vit_large(
            img_size=(384, 384), patch_size=16, num_frames=64, tubelet_size=2, use_rope=True, use_sdpa=True,
            use_silu=False, wide_silu=True, uniform_power=False, img_temporal_dim_size=1, interpolate_rope=True,
            modality_embedding=True, n_output_distillation=1)
        enc.eval().requires_grad_(False).to(ex.device, dtype=torch.bfloat16)
        ex.enc.encoder, ex.enc.blocks = enc, enc.blocks
        _check_changed(old, enc, spec.name)
        ex.spec = spec
        return ex
    if base_name == "vggt_1b":
        from vggt.models.aggregator import Aggregator

        ex = VG.VGGTExtractor(dataclasses.replace(spec, name=base_name), device)
        old = {k: v.detach().cpu().clone() for k, v in ex.agg.state_dict().items()}
        for h in ex._hooks:
            h.remove()
        ex._hooks.clear()
        torch.manual_seed(SEED)
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        agg = agg.to(ex.device).to(torch.float32).eval().requires_grad_(False)
        agg.cached_layer_indices = set(VG.VGGT_AGG_LAYER_INDEX.values())

        def _hook(_m, _inp, out):
            ex._captured["enc"] = out["x_norm_patchtokens"]
            ex._captured["enc_cls"] = out["x_norm_clstoken"]

        ex._hooks.append(agg.patch_embed.register_forward_hook(_hook))
        ex.agg = agg
        _check_changed(old, agg, spec.name)
        ex.spec = spec
        return ex
    raise KeyError(spec.name)
