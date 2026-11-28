"""FLUX.1-schnell (protocol v2_fair).

Wraps v1 :class:`mass_probe.features.flux_backbone.FluxFeatureExtractor` (imported for reuse only):
VAE fp32 posterior mean, (mean-shift)xscale; transformer bf16 weights + bf16 autocast; empty prompt: CLIP-L pooled +
T5-XXL(256) bf16, guidance=None, no CFG; 2x2 pack -> token grid S/16; positions D7/D13/D19 (double-stream), S13/S26/S38 (single-stream).

Noise (v2): no longer reuses the DDPM t grid via v1's sigma=t/1000 (sigma<=0.4); uses the unified sigma grid {0,.150,.255,.420,.671};
the network receives ``timestep=sigma`` (v1 convention: FluxTransformer2DModel multiplies by 1000 internally), x_sigma=(1-sigma)x0+sigma*eps, no resolution shift.
"""

from __future__ import annotations

from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "flux"
POSITIONS = ("D7", "D13", "D19", "S13", "S26", "S38")
_PRECISION = ("transformer bf16 weights + bf16 autocast; VAE fp32 ((mean-shift)*scale); CLIP-L + T5-XXL bf16 "
              "(empty prompt, max_seq 256), guidance=None, no CFG")


def _weights() -> str:
    from mass_probe.features.flux_backbone import FLUX_SPECS

    return FLUX_SPECS["flux_schnell"].weights_dir


SPECS: Dict[str, ModelSpec] = {
    "flux_schnell": ModelSpec(
        name="flux_schnell", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=4, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "S38",
           
            "repo_id": "AI-ModelScope/FLUX.1-schnell (= black-forest-labs/FLUX.1-schnell)", "approx_params_m": 11900.0,
            "arch": "flux", "v1_backbone": "mass_probe.features.flux_backbone.FluxFeatureExtractor",
            "timestep_input": "timestep = sigma (diffusers x1000 inside); no resolution shift",
            "v1_sigma_grid_mass": [0.0, 0.05, 0.1, 0.2, 0.4], "v1_sigma_grid_material": [0.05, 0.1, 0.2],
        },
        **common_spec_kwargs(),
    ),
}


class FluxExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        from mass_probe.features.flux_backbone import FLUX_SPECS, FluxFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = FluxFeatureExtractor(FLUX_SPECS["flux_schnell"], task="mass", device=device,
                                       autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)


def build(spec: ModelSpec, device: str = "cuda:0") -> FluxExtractor:
    return FluxExtractor(spec, device)
