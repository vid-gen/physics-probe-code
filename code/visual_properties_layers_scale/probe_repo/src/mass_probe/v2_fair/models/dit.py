"""DiT-XL/2 (protocol v2_fair).

Wraps v1 :class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor` (imported for reuse only):
mass 256 uses DiT-XL-2-256, material 512 uses DiT-XL-2-512 (same as v1; chosen automatically from the input side, lazily loaded);
fp32 weights + bf16 autocast; null class 1000, no CFG; VAE fp32 posterior mean x0.18215.
Positions: L4 / L8 / L14 / L21 / L28, unified with sit/repa (one forward pass; v1 main rows used L7/L14/L21/L28,
L4/L8 were the v1 supplementary row dit_xl2_l4l8). Hooks are the same as v1 ``sit_backbone.DitDepthsFeatureExtractor`` (used for the v1 L4/L8 backfill).

Geometry (v2): material drops v1's "centroid square crop" and uses the same whole-image white-background letterbox -> 512 as the other models.
Noise (v2): integer t of equal SNR under the DDPM linear schedule: sigma {0,.150,.255,.420,.671} -> t {0,50,100,200,400} (= v1 grid).
"""

from __future__ import annotations

from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import (
    MODEL_SCHEDULE,
    SIGMA_GRID_MASS,
    NoisyLatentExtractor,
    common_spec_kwargs,
    ddpm_alphas_cumprod,
    ddpm_t_for_sigma,
)

FAMILY = "dit"
POSITIONS = ("L4", "L8", "L14", "L21", "L28")
DEPTHS = tuple(int(p[1:]) for p in POSITIONS)
_PRECISION = "fp32 weights + bf16 autocast; VAE fp32 (posterior mean x0.18215); null class 1000, no CFG"


def _dirs():
    from mass_probe.features.diffusion_backbone import DIFFUSION_SPECS

    s = DIFFUSION_SPECS["dit_xl2"]
    return s.weights_dir, s.weights_dir_material


def _spec() -> ModelSpec:
    w256, w512 = _dirs()
    ac = ddpm_alphas_cumprod(MODEL_SCHEDULE["dit_xl2"])
    return ModelSpec(
        name="dit_xl2", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=w256,
        batch_size=32, batch_size_material=8, model_dtype="float32", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L28",
            "repo_id": "facebook/DiT-XL-2-256 (mass, side 256) + facebook/DiT-XL-2-512 (material, side 512)",
            "weights_dir_by_side": {"256": w256, "512": w512}, "approx_params_m": 675.1, "arch": "dit",
            "v1_backbone": "mass_probe.features.sit_backbone.DitDepthsFeatureExtractor (DiffusionFeatureExtractor, hooks on L4/L8/L14/L21/L28)",
            "ddpm_schedule": "linear 1e-4-0.02",
            "sigma_to_ddpm_t": {f"{s:.3f}": ddpm_t_for_sigma(s, ac) for s in SIGMA_GRID_MASS},
            "v1_positions_main_row": ["L7", "L14", "L21", "L28"],
            "v1_positions_backfill_row": ["L4", "L8"],
            "positions_note": "Protocol decision: candidates L4/L8/L14/L21/L28 (= sit/repa), one forward; v1 L7 dropped",
            "params_M": 675.1,
            "params_note": "Protocol decision: 675.1 M = denoiser only (same convention as sit); v1 leaderboard listed 749.8",
            "v1_params_m": 749.8,
            "material_geometry_change": "v1 centroid square crop -> v2 whole-image letterbox 512",
        },
        **common_spec_kwargs(),
    )


SPECS: Dict[str, ModelSpec] = {"dit_xl2": _spec()}


class DitExtractor(NoisyLatentExtractor):
    kind = "ddpm"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self._device = device
        self._by_side: Dict[int, object] = {}
        self.v1 = self._v1_for_side(int(spec.input_side))
        ref = ddpm_alphas_cumprod(MODEL_SCHEDULE["dit_xl2"]).to(torch.float64)
        if float((self.v1.alphas_cumprod.cpu() - ref).abs().max()) > 0:
            raise RuntimeError("v1 DiT scheduler alphas_cumprod != noise.py linear table")

    def _v1_for_side(self, side: int):
        """256 -> DiT-XL-2-256 (v1 task=mass); 512 -> DiT-XL-2-512 (v1 task=material). Other sides raise an error."""
        import torch

        from mass_probe.features.sit_backbone import DitDepthsFeatureExtractor, DitDepthsSpec

        side = int(side)
        if side not in (256, 512):
            raise ValueError(f"dit_xl2: only 256/512 inputs are supported, got {side}")
        if side not in self._by_side:
            for s in list(self._by_side):
                self._by_side.pop(s).close()
            torch.cuda.empty_cache()
            self._by_side[side] = DitDepthsFeatureExtractor(
                DitDepthsSpec("dit_xl2", "dit_xl2", DEPTHS), task="mass" if side == 256 else "material", device=self._device,
                autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)
            self._lat_src = None
        self.v1 = self._by_side[side]
        return self.v1

    @property
    def device(self):
        import torch

        return torch.device(self._device)


def build(spec: ModelSpec, device: str = "cuda:0") -> DitExtractor:
    return DitExtractor(spec, device)
