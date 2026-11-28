"""All-layer (every transformer block output) single-image specs for the layerwise run (paper_runs_20261106_layerwise).

Used through 00_extract.py's ``--model lw_v2f:<name>`` hook.  Each spec = the frozen v2_fair / paper_runs_20261105 spec
of the same model with (a) positions = every block output, (b) for the generative models a single sigma = the sigma
selected on validation in the previous round.  Everything else (side, resize, precision, pooling, noise seeds, extra)
is unchanged, so the previous candidate keys are reproduced exactly (same key names).

Layer numbering: 1-based block index ("L01" / "L1" = output of block 0).  Key names keep each model's original
convention (zero-padded for DINOv3 / venc models, unpadded for LTX / Cosmos / VGGT).
  dinov3_vitl16  : L01..L24  (model.norm(hidden_states[l]) patch tokens, = frozen)
  vjepa21_vitl   : L01..L24  (venc block outputs, residual stream before final norm)
  qwen3vl_8b_vis : L01..L27  (vision tower blocks, before merger)
  ltx25_22b      : L1..L48   (transformer_blocks[d-1] video tokens), sigma 0.420 (mass and material)
  vggt_1b        : enc + L1..L24 (aggregator block-pair k output cat(frame, global), no final norm; enc = DINOv2 patch
                   encoder output) -- block-pair = one frame-attention block + one global-attention block
  cosmos25_2b    : L1..L28   (transformer_blocks[d-1]), sigma 0.255 (mass and material)
"""
from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SIGMA = {"ltx25_22b": 0.42, "cosmos25_2b": 0.255}
NAMES = ("dinov3_vitl16", "vjepa21_vitl", "qwen3vl_8b_vis", "ltx25_22b", "vggt_1b", "cosmos25_2b")


def positions_for(name: str):
    if name == "dinov3_vitl16" or name == "vjepa21_vitl":
        return tuple(f"L{l:02d}" for l in range(1, 25))
    if name == "qwen3vl_8b_vis":
        return tuple(f"L{l:02d}" for l in range(1, 28))
    if name == "ltx25_22b":
        return tuple(f"L{l}" for l in range(1, 49))
    if name == "cosmos25_2b":
        return tuple(f"L{l}" for l in range(1, 29))
    if name == "vggt_1b":
        return ("enc",) + tuple(f"L{l}" for l in range(1, 25))
    raise KeyError(name)


def _base_spec(name: str):
    if name in ("vjepa21_vitl", "qwen3vl_8b_vis"):
        import venc_v2f
        return venc_v2f.SPECS[name]
    from mass_probe.v2_fair import registry
    return registry.get_spec(name)


def make_spec(name: str):
    s = _base_spec(name)
    kw: dict[str, Any] = {"positions": positions_for(name)}
    if name in SIGMA:
        kw["noise_grid"] = (SIGMA[name],)
        kw["noise_grid_material"] = (SIGMA[name],)
    extra = dict(s.extra)
    extra["layerwise"] = "paper_runs_20261106_layerwise: all block outputs, 1-based; " + (
        f"single sigma {SIGMA[name]} (previous round val-selected)" if name in SIGMA else "noise-free")
    kw["extra"] = extra
    return dataclasses.replace(s, **kw)


class _LazySpecs(dict):
    def __missing__(self, k):
        if k not in NAMES:
            raise KeyError(k)
        v = make_spec(k)
        self[k] = v
        return v


SPECS = _LazySpecs()


def build(spec, device: str = "cuda:0"):
    name = spec.name
    if name in ("vjepa21_vitl", "qwen3vl_8b_vis"):
        import venc_v2f
        return venc_v2f.build(spec, device)
    if name == "dinov3_vitl16":
        from mass_probe.v2_fair.models import dinov3
        return dinov3.build(spec, device)
    if name == "ltx25_22b":
        from mass_probe.v2_fair.models import ltx25
        return ltx25.build(spec, device)
    if name == "cosmos25_2b":
        from mass_probe.features import cosmos_backbone as CB
        depths = tuple(range(1, 29))
        CB.COSMOS_BLOCK_DEPTHS = depths
        CB.COSMOS_POSITIONS = tuple(f"L{d}" for d in depths)
        from mass_probe.v2_fair.models import cosmos
        ex = cosmos.build(spec, device)
        if tuple(ex.v1.positions) != tuple(spec.positions):
            raise RuntimeError(f"cosmos positions patch failed: {ex.v1.positions}")
        return ex
    if name == "vggt_1b":
        from mass_probe.v2_fair.models import vggt as V
        V.VGGT_AGG_LAYER_INDEX = {f"L{k}": k - 1 for k in range(1, 25)}
        V.VGGT_POSITIONS = ("enc",) + tuple(V.VGGT_AGG_LAYER_INDEX)
        V.VGGT_DIMS = {"enc": 1024, **{p: 2048 for p in V.VGGT_AGG_LAYER_INDEX}}
        ex = V.build(spec, device)
        return ex
    raise KeyError(name)
