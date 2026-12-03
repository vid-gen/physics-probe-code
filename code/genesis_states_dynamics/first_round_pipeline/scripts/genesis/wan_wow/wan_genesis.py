"""Extract all 30 WoW transformer blocks from Genesis clips without image conditioning.
Inputs are RGB clips in [0, 1] with 1 + 4k frames. Each block returns a
[B, 1536, 1 + k, H/16, W/16] feature map for each selected noise level."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from mass_probe.features.diffusion_backbone import layer_key
from mass_probe.features.wan_backbone import (
    WAN_MASS_TIMESTEPS,
    wan_latent_frame_groups,
    wan_latent_num_frames,
)

N_BLOCKS = 30
ALL_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in range(1, N_BLOCKS + 1))
SIGMA_T: tuple[int, ...] = tuple(WAN_MASS_TIMESTEPS)
SIGMA_NAMES: tuple[str, ...] = tuple(f"t{t}" for t in SIGMA_T)

MODEL_ROWS: dict[str, dict] = {
    "wow_1p3b": dict(kind="wow", y_mode="mask0", size=384, frames="prefix"),
}


class _AllBlocksMixin:
    """Replace the 5-position hooks with hooks on all 30 ``blocks[i]`` (same hook body as the parent)."""

    def _hook_all_blocks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        n = len(self.denoiser.blocks)
        if n != N_BLOCKS:
            raise ValueError(f"expected {N_BLOCKS} blocks, got {n}")
        for d in range(1, n + 1):
            self._hooks.append(self.denoiser.blocks[d - 1].register_forward_hook(self._make_hook(f"L{d}")))

    @property
    def positions(self) -> tuple[str, ...]:
        return ALL_POSITIONS


def _wow_class():
    from mass_probe.features.wow_backbone import WowVideoFeatureExtractor

    class WowVideoAllBlocks(_AllBlocksMixin, WowVideoFeatureExtractor):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._hook_all_blocks()

    return WowVideoAllBlocks


class GenesisWan:
    """WoW encoder and preprocessing for Genesis clips."""

    def __init__(self, row: str, device: str = "cuda:0"):
        if row not in MODEL_ROWS:
            raise ValueError(row)
        self.row = row
        self.cfg = MODEL_ROWS[row]
        from mass_probe.features.wow_backbone import WOW_SPECS

        self.ex = _wow_class()(WOW_SPECS[row], task="mass", device=device)
        self.device = self.ex.device
        self.size = int(self.cfg["size"])

    @staticmethod
    def latent_groups(num_frames: int) -> list[list[int]]:
        return wan_latent_frame_groups(num_frames)

    @torch.no_grad()
    def run(self, video01: torch.Tensor, timesteps: Sequence[int] = SIGMA_T,
            callback: Callable[[int, dict[int, torch.Tensor]], None] | None = None) -> dict | None:
        """One clip -> per-timestep all-block token maps.

        Calls ``callback(t, {i: [B,1536,F,gh,gw] fp32})`` per timestep (keeps peak memory at one sigma);
        if no callback, returns ``{t: {i: map}}``.
        """
        if video01.dim() != 5 or video01.shape[1] != 3:
            raise ValueError(f"video01 must be [B,3,T,S,S], got {tuple(video01.shape)}")
        wan_latent_num_frames(video01.shape[2])
        x = video01.to(self.device, torch.float32) * 2.0 - 1.0
        ex = self.ex
        latents = ex.encode_video(x)
        out = {} if callback is None else None
        for t in timesteps:
            y = ex.video_condition_y(x, latents)
            feats = ex.features_from_video_latents_y(latents, y, [int(t)])
            maps = {d - 1: feats[layer_key(f"L{d}", int(t))] for d in range(1, N_BLOCKS + 1)}
            del feats
            if callback is None:
                out[int(t)] = maps
            else:
                callback(int(t), maps)
                del maps
        return out

    def describe(self) -> dict:
        d = self.ex.describe()
        d.update(row=self.row, row_cfg=self.cfg, positions=list(ALL_POSITIONS),
                 hook="every blocks[i] output, i=0..29 (name L{i+1}); hooks of the parent removed and re-registered",
                 pixel_norm="video01*2-1 (= diffusion_backbone.to_m11)")
        return d
