"""Stable Diffusion 3.5-medium (MMDiT-X; protocol v2_fair).

Wraps v1 :class:`mass_probe.features.sd3_backbone.Sd3FeatureExtractor` (imported for reuse only):
VAE fp32 (mean-shift)x1.5305; transformer bf16 weights + bf16 autocast; empty prompt: CLIP-L/G penultimate layer + all-zero T5 placeholder
(v1 did not download T5, = official text_encoder_3=None), no CFG; positions L6/L9/L12/L15/L18/L24 (the 6 used by v1).
Noise: the sigma grid is used directly, x_sigma=(1-sigma)x0+sigma*eps, ``timestep=1000*sigma``, no scheduler shift (v1 convention).
"""

from __future__ import annotations

from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "sd35"
POSITIONS = ("L6", "L9", "L12", "L15", "L18", "L24")
_PRECISION = ("transformer bf16 weights + bf16 autocast; VAE fp32 ((mean-shift)*scale); CLIP-L/G bf16 penultimate + "
              "T5 zeros placeholder (text_encoder_3=None), no CFG")


def _weights() -> str:
    from mass_probe.features.sd3_backbone import SD3_SPECS

    return SD3_SPECS["sd35_medium"].weights_dir


SPECS: Dict[str, ModelSpec] = {
    "sd35_medium": ModelSpec(
        name="sd35_medium", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L24",
           
            "repo_id": "AI-ModelScope/stable-diffusion-3.5-medium (= stabilityai/stable-diffusion-3.5-medium)",
            "approx_params_m": 2469.7, "arch": "sd3", "v1_backbone": "mass_probe.features.sd3_backbone.Sd3FeatureExtractor",
            "timestep_input": "1000*sigma, no shift",
        },
        **common_spec_kwargs(),
    ),
}


class Sd35Extractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        from mass_probe.features.sd3_backbone import SD3_SPECS, Sd3FeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = Sd3FeatureExtractor(SD3_SPECS["sd35_medium"], task="mass", device=device,
                                      autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)


def build(spec: ModelSpec, device: str = "cuda:0") -> Sd35Extractor:
    return Sd35Extractor(spec, device)
