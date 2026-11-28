"""SD1.5 / SD2.1-base UNet (protocol v2_fair).

Wraps v1 :class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor` (imported for reuse only):
VAE fp32 posterior mean x0.18215; the UNet loads the fp16 variant and converts to fp32 weights + bf16 autocast; empty-prompt CLIP text embedding
(fp32), no CFG; positions down3 / mid / up0..up3 (the 6 v1 positions, grids for a 256 input: 4/4/8/16/32/32).

Noise (v2): integer t of equal SNR to the sigma grid under the DDPM scaled_linear schedule (noise.py):
sigma {0,.150,.255,.420,.671} -> t {0,32,99,261,568} (v1 used {0,50,100,200,400}, not equal-SNR).
"""

from __future__ import annotations

from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import (
    MODEL_SCHEDULE,
    NoisyLatentExtractor,
    common_spec_kwargs,
    ddpm_alphas_cumprod,
    ddpm_t_for_sigma,
    SIGMA_GRID_MASS,
)

FAMILY = "sd_unet"
POSITIONS = ("down3", "mid", "up0", "up1", "up2", "up3")
_PRECISION = ("UNet fp16-variant weights cast to fp32 + bf16 autocast; VAE fp32 (posterior mean x0.18215); "
              "text encoder fp32 (empty prompt, no CFG)")


def _weights(name: str) -> str:
    from mass_probe.features.diffusion_backbone import DIFFUSION_SPECS

    return DIFFUSION_SPECS[name].weights_dir


def _spec(name: str, repo: str, params_m: float) -> ModelSpec:
    ac = ddpm_alphas_cumprod(MODEL_SCHEDULE[name])
    return ModelSpec(
        name=name, family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(name),
        batch_size=32, batch_size_material=8, model_dtype="float32", autocast_dtype="bfloat16",
        extra={
            "validity_position": "up1",
           
            "repo_id": repo, "approx_params_m": params_m, "arch": "unet",
            "v1_backbone": "mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor",
            "ddpm_schedule": "scaled_linear 0.00085-0.012",
            "sigma_to_ddpm_t": {f"{s:.3f}": ddpm_t_for_sigma(s, ac) for s in SIGMA_GRID_MASS},
            "v1_mass_t_grid": [0, 50, 100, 200, 400], "v1_material_t_grid": [50, 100, 200],
            "conditioning": "empty prompt CLIP text embedding, no CFG",
        },
        **common_spec_kwargs(),
    )


SPECS: Dict[str, ModelSpec] = {
    "sd15_unet": _spec("sd15_unet", "stable-diffusion-v1-5/stable-diffusion-v1-5", 859.5),
    "sd21_unet": _spec("sd21_unet", "AI-ModelScope/stable-diffusion-2-1-base (= stabilityai/stable-diffusion-2-1-base)", 865.9),
}


class SdUnetExtractor(NoisyLatentExtractor):
    kind = "ddpm"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        from mass_probe.features.diffusion_backbone import DIFFUSION_SPECS, DiffusionFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = DiffusionFeatureExtractor(DIFFUSION_SPECS[spec.name], task="mass", device=device,
                                            autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)
        ref = ddpm_alphas_cumprod(MODEL_SCHEDULE[spec.name]).to(torch.float64)
        if float((self.v1.alphas_cumprod.cpu() - ref).abs().max()) > 0:
            raise RuntimeError("v1 scheduler alphas_cumprod != noise.py scaled_linear table")


def build(spec: ModelSpec, device: str = "cuda:0") -> SdUnetExtractor:
    return SdUnetExtractor(spec, device)
