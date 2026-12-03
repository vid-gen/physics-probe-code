"""Single-frame WoW-1-Wan-1.3B features for mass and material probing.

The 36 input channels combine the noisy 16-channel latent from the Wan VAE
with four zero mask channels and the 16-channel padding latent. The block hooks
record L6, L12, L18, L24 and L30. At positive noise levels the adapter
averages the maps across four seeds."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "wow"
POSITIONS = ("L6", "L12", "L18", "L24", "L30")
_PRECISION = ("transformer bf16 weights + bf16 autocast; Wan-VAE fp32 (per-channel normalised posterior mean); "
              "umT5 bf16 empty prompt (512), no CFG; single frame T=1; WoW y = cat([mask 0 (4), steady-state pad latent (16)])")


def _weights() -> str:
    from mass_probe.features.wow_backbone import WOW_SPECS

    return WOW_SPECS["wow_1p3b"].weights_dir


def _spec_kwargs():
    kw = dict(common_spec_kwargs())
    kw["env"] = "wow_probe"
    return kw


SPECS: Dict[str, ModelSpec] = {
    "wow_1p3b": ModelSpec(
        name="wow_1p3b", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L30",
            "exclude_from_invalid_union": True,
            "repo_id": "X-Humanoid/WoW-1-Wan-1.3B-2M @2a35e8d WoW_video_dit.pt -> diffusers WanTransformer3DModel(in_channels=36)",
            "approx_params_m": 1419.1, "arch": "wow",
            "v1_backbone": "mass_probe.features.wow_backbone.WowFeatureExtractor (y_mode mask0)",
            "frames": "single frame T=1", "timestep_input": "1000*sigma, no flow_shift",
            "role": "world model row added to v2_fair (2026-11)",
        },
        **_spec_kwargs(),
    ),
}


class WowExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        from mass_probe.features.wow_backbone import WOW_SPECS, WowFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = WowFeatureExtractor(WOW_SPECS[spec.name], task="mass", device=device,
                                      autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)

    def _maps_at_t(self, x01: torch.Tensor, t: int, seed: Optional[int]) -> Dict[str, torch.Tensor]:
        lat = self._latents(x01)
        v1 = self._v1_for_side(int(x01.shape[-1]))
        y = v1.condition_y(lat)
        if int(t) == 0:
            self.n_forwards += 1
            return v1._forward(torch.cat([lat, y], dim=1), 0)
        shape = tuple(lat.shape[1:])
        if seed is not None:
            eps = self._noise(shape, seed)
            x_t = v1.add_noise(lat, eps.expand_as(lat), int(t))
            self.n_forwards += 1
            return v1._forward(torch.cat([x_t, y], dim=1).contiguous(), int(t))
        b, k = lat.shape[0], len(self.noise_seeds)
        eps = torch.cat([self._noise(shape, s) for s in self.noise_seeds], 0)
        x0 = lat[:, None].expand(b, k, *shape)
        x_t = v1.add_noise(x0, eps[None].expand(b, k, *shape), int(t))
        y_k = y[:, None].expand(b, k, *y.shape[1:]).reshape(b * k, *y.shape[1:])
        x_in = torch.cat([x_t.reshape(b * k, *shape), y_k], dim=1).contiguous()
        feats = v1._forward(x_in, int(t))
        self.n_forwards += 1
        return {p: f.reshape(b, k, *f.shape[1:]).mean(1) for p, f in feats.items()}


def build(spec: ModelSpec, device: str = "cuda:0") -> WowExtractor:
    return WowExtractor(spec, device)
