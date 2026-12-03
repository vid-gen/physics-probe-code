"""Single-frame features from the post-trained Cosmos-Predict2.5-2B in Text2World mode.

The Wan2.1 VAE encodes the frame in fp32. The adapter runs the transformer with
an empty prompt, zero condition mask and the selected flow-noise level.
At positive noise levels it averages the maps from four fixed seeds."""

from __future__ import annotations

from typing import Dict

import torch

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "cosmos"
POSITIONS = ("L4", "L7", "L14", "L21", "L28")
_PRECISION = ("transformer bf16 weights + bf16 autocast; Wan2.1 VAE fp32 (per-channel normalised posterior mean); "
              "Cosmos-Reason1 empty-string text embedding (bf16), no CFG; Text2World (condition/padding mask 0); single frame T=1")


def _weights() -> str:
    from mass_probe.features.cosmos_backbone import COSMOS_SPECS

    s = COSMOS_SPECS["cosmos25_2b"]
    return f"{s.weights_dir}/{s.ckpt}"


def _spec_kwargs():
    kw = dict(common_spec_kwargs())
    kw["env"] = "cosmos_probe"
    return kw


SPECS: Dict[str, ModelSpec] = {
    "cosmos25_2b": ModelSpec(
        name="cosmos25_2b", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L28",
            "exclude_from_invalid_union": True,
            "repo_id": "nv-community/Cosmos-Predict2.5-2B base/post-trained/81edfebe (modelscope mirror)",
            "approx_params_m": 2059.2, "arch": "cosmos",
            "v1_backbone": "mass_probe.features.cosmos_backbone.CosmosFeatureExtractor",
            "frames": "single frame T=1", "timestep_input": "sigma (= v1 cosmos_timestep), no shift",
            "role": "world model row added to v2_fair (2026-11)",
        },
        **_spec_kwargs(),
    ),
}


class CosmosExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        from mass_probe.features.cosmos_backbone import COSMOS_SPECS, CosmosFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = CosmosFeatureExtractor(COSMOS_SPECS[spec.name], task="mass", device=device,
                                         autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)


def build(spec: ModelSpec, device: str = "cuda:0") -> CosmosExtractor:
    return CosmosExtractor(spec, device)
