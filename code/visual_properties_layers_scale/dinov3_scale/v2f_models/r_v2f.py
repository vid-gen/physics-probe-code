"""All-layer single-image specs for the DINOv3 size series (temporal_and_shape_controls).

Used through 00_extract.py's ``--model r_v2f:<name>``.  Each spec = the frozen v2_fair registry spec of the same
DINOv3 variant (mass_probe.v2_fair.models.dinov3: 256 letterbox, fp32 weights + bf16 autocast, model.norm(hidden_states[l])
patch tokens, same pooling) with only positions = every block output (1-based, "L01".."L<n>").  The previous
candidate layers {ceil(L/4), ceil(L/2), ceil(3L/4), L} keep their key names, so the frozen v2_fair ridge results in
$PROBE_REPO/results/v2_fair/mass136/<model>/candidates.csv are the per-model anchors.
Copied from paper_runs_20261106_layerwise/H/v2f_models/lw_v2f.py (DINOv3-L spec identical to that round).
"""
from __future__ import annotations

import dataclasses
from typing import Any

NLAYERS = {"dinov3_vits16": 12, "dinov3_vitb16": 12, "dinov3_vitl16": 24, "dinov3_vith16plus": 32, "dinov3_vit7b16": 40}
NAMES = tuple(NLAYERS)


def positions_for(name: str):
    return tuple(f"L{l:02d}" for l in range(1, NLAYERS[name] + 1))


def make_spec(name: str):
    from mass_probe.v2_fair import registry
    s = registry.get_spec(name)
    extra = dict(s.extra)
    extra["layerwise"] = "temporal_and_shape_controls R: all block outputs, 1-based; noise-free"
    kw: dict[str, Any] = {"positions": positions_for(name), "extra": extra}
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
    if spec.name not in NAMES:
        raise KeyError(spec.name)
    from mass_probe.v2_fair.models import dinov3
    return dinov3.build(spec, device)
