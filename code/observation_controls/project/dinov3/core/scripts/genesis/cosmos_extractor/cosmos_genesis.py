"""Genesis wrapper for Cosmos-Predict2.5-2B (plan genesis v1.0 §2.3, U10).

Model side identical to the previous rounds (world-model single-frame / ABO-spins):
``mass_probe.features.cosmos_backbone.CosmosVideoFeatureExtractor`` unchanged (import only):
same Wan2.1 VAE (fp32, posterior mean, (z-mean)/std), Text2World (all latent frames noised,
condition/padding mask 0, fps=None), timestep input = sigma, no shift, cr1 empty-prompt embedding,
no CFG, bf16 weights + bf16 autocast, frame-sequential K=4 noise (seeds 1000..1003), sigma grid
t in {0,150,255,420,671}; layer naming L{d} = output of transformer_blocks[d-1] (before norm_out).

Only change: hooks on **all 28** blocks (L1..L28) instead of the 5 positions L4/7/14/21/28
(plan §2.3 "28 块全取"). Hooks are re-registered in a subclass; the base module is not edited.

API:
    ext = CosmosGenesisExtractor("cosmos25_2b", device="cuda:0")
    for t, grid in ext.iter_sigma_grids(video_m11):   # video_m11 [1,3,T,H,W] in [-1,1], T = 1+4k
        grid: [L=28, F, gh, gw, D=2048] fp32 (K-averaged for t>0; same arithmetic as features_from_video_latents)
"""
from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get('DATA_ROOT', '.'))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
_REPO = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), "dinov3/core"))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from mass_probe.features.cosmos_backbone import (
    COSMOS_MASS_TIMESTEPS,
    COSMOS_SPECS,
    CosmosVideoFeatureExtractor,
)
from mass_probe.features.diffusion_backbone import layer_key
from mass_probe.features.wan_backbone import wan_latent_num_frames

N_BLOCKS = 28
ALL_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in range(1, N_BLOCKS + 1))
SIGMA_KEYS: tuple[int, ...] = tuple(COSMOS_MASS_TIMESTEPS)


class CosmosGenesisExtractor(CosmosVideoFeatureExtractor):
    """CosmosVideoFeatureExtractor with forward hooks on all 28 transformer blocks."""

    def __init__(self, name: str, device: str = "cuda:0") -> None:
        super().__init__(COSMOS_SPECS[name], task="mass", device=device)
        for h in self._hooks:
            h.remove()
        self._hooks = []
        blocks = self.denoiser.transformer_blocks
        if len(blocks) != N_BLOCKS:
            raise RuntimeError(f"expected {N_BLOCKS} blocks, got {len(blocks)}")
        for i, blk in enumerate(blocks):
            self._hooks.append(blk.register_forward_hook(self._make_hook(f"L{i + 1}")))

    @property
    def positions(self) -> tuple[str, ...]:
        return ALL_POSITIONS

    @torch.no_grad()
    def iter_sigma_grids(self, video_m11: torch.Tensor, timesteps: Sequence[int] = SIGMA_KEYS
                         ) -> Iterator[tuple[int, torch.Tensor]]:
        """Yield ``(t, grid [28, F, gh, gw, 2048] fp32)`` per sigma key; batch size must be 1."""
        if video_m11.shape[0] != 1:
            raise ValueError("batch size 1 only")
        wan_latent_num_frames(video_m11.shape[2])
        lat = self.encode_video(video_m11)
        for t in timesteps:
            feats = self.features_from_video_latents(lat, [int(t)])
            grid = torch.stack([feats[layer_key(p, int(t))][0] for p in ALL_POSITIONS], 0)
            del feats
            yield int(t), grid.permute(0, 2, 3, 4, 1).contiguous()

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d["positions"] = list(ALL_POSITIONS)
        d["hook"] = "transformer_blocks[d-1] output (before norm_out), all 28 blocks (Genesis plan 2.3)"
        d["genesis_wrapper"] = "scripts/genesis/cosmos_extractor/cosmos_genesis.py CosmosGenesisExtractor (subclass; base module unchanged)"
        return d
