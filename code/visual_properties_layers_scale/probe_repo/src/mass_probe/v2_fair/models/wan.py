"""Wan2.1-T2V-1.3B single-frame (T=1) mode (protocol v2_fair).

Wraps v1 :class:`mass_probe.features.wan_backbone.WanFeatureExtractor` (imported for reuse only):
single frame -> causal Wan-VAE fp32 posterior mean, per-channel (mean-mu)/sigma normalisation -> latent [16,1,S/8,S/8]; transformer bf16 weights +
bf16 autocast; empty prompt umT5 (512, bf16), no CFG, no negative prompt; positions L6/L12/L18/L24/L30 (the 5 used by v1).
Noise: the sigma grid is used directly, x_sigma=(1-sigma)x0+sigma*eps, ``timestep=1000*sigma``, no flow_shift (v1 convention).
"""

from __future__ import annotations

from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "wan"
POSITIONS = ("L6", "L12", "L18", "L24", "L30")
_PRECISION = ("transformer bf16 weights + bf16 autocast; Wan-VAE fp32 (per-channel normalised posterior mean); "
              "umT5 bf16 empty prompt (512), no CFG; single frame T=1")


def _weights() -> str:
    from mass_probe.features.wan_backbone import WAN_SPECS

    return WAN_SPECS["wan21_1p3b"].weights_dir


SPECS: Dict[str, ModelSpec] = {
    "wan21_1p3b": ModelSpec(
        name="wan21_1p3b", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L30",
           
            "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers (modelscope mirror)", "approx_params_m": 1418.9, "arch": "wan",
            "v1_backbone": "mass_probe.features.wan_backbone.WanFeatureExtractor", "frames": "single frame T=1",
            "timestep_input": "1000*sigma, no flow_shift",
        },
        **common_spec_kwargs(),
    ),
}


class WanExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        from mass_probe.features.wan_backbone import WAN_SPECS, WanFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = WanFeatureExtractor(WAN_SPECS["wan21_1p3b"], task="mass", device=device,
                                      autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)


def build(spec: ModelSpec, device: str = "cuda:0") -> WanExtractor:
    return WanExtractor(spec, device)
