"""the pipeline Genesis adapter: Wan2.1-T2V-1.3B / WoW-1-Wan-1.3B-2M on Genesis clips, ALL 30 blocks hooked.

Plan: diffusion_encoder/plans/genesis_plan_v1.0.txt  §2.1 / §2.2 / §7 decision (model side identical to the
previous rounds).  Nothing here re-implements the model path: the extractor classes are the previous
rounds' ``WanVideoFeatureExtractor`` (wan_backbone.py:535) and ``WowVideoFeatureExtractor``
(wow_backbone.py:455) **unchanged** (same VAE fp32 posterior mean + per-channel normalisation, flow
noise x=(1-s)x0+s*eps with s=t/1000, timestep=1000*s, frame-sequential K=4 noise seeds 1000..1003
(wan_backbone.py:480-495, 546-552), sigma=0 single forward, empty umT5 prompt, bf16 weights + bf16
autocast, K-average of the fp32 token maps before pooling (wan_backbone.py:575-579)).

The only change is the hook set: the parent registers hooks on blocks[5,11,17,23,29] (L6..L30); this
subclass removes them and hooks every ``blocks[i]`` (i = 0..29, names "L1".."L30" = 1-based depth,
same naming rule as before: "L{d}" = output of blocks[d-1], before norm_out).

Input: ``video01 [B, 3, T, S, S]`` float in [0, 1] (T = 1 + 4k, S % 16 == 0); converted to [-1, 1] with
``x*2-1`` (= diffusion_backbone.to_m11, mean = std = 0.5).  Output: per timestep key t, dict
``{block_index i: [B, 1536, F, S/16, S/16] fp32}`` where F = 1 + (T-1)//4 latent frames, latent frame 0
<-> clip frame 0, latent frame f >= 1 <-> clip frames 4f-3 .. 4f (wan_backbone.wan_latent_frame_groups).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from mass_probe.features.diffusion_backbone import layer_key
from mass_probe.features.wan_backbone import (
    WAN_MASS_TIMESTEPS,
    WAN_SPECS,
    WanVideoFeatureExtractor,
    wan_latent_frame_groups,
    wan_latent_num_frames,
)

N_BLOCKS = 30
ALL_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in range(1, N_BLOCKS + 1))
SIGMA_T: tuple[int, ...] = tuple(WAN_MASS_TIMESTEPS)
SIGMA_NAMES: tuple[str, ...] = tuple(f"t{t}" for t in SIGMA_T)

MODEL_ROWS: dict[str, dict] = {
    "wan21_1p3b": dict(kind="wan", y_mode=None, size=384, frames="prefix"),
    "wan21_1p3b_256_17f": dict(kind="wan", y_mode=None, size=256, frames=17),
    "wow_1p3b": dict(kind="wow", y_mode="mask0", size=384, frames="prefix"),
    "wow_1p3b_i2v": dict(kind="wow", y_mode="i2v_self", size=384, frames="prefix"),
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


class WanVideoAllBlocks(_AllBlocksMixin, WanVideoFeatureExtractor):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._hook_all_blocks()


def _wow_class():
    from mass_probe.features.wow_backbone import WowVideoFeatureExtractor

    class WowVideoAllBlocks(_AllBlocksMixin, WowVideoFeatureExtractor):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._hook_all_blocks()

    return WowVideoAllBlocks


class GenesisWan:
    """Model wrapper for one the pipeline model row."""

    def __init__(self, row: str, device: str = "cuda:0"):
        if row not in MODEL_ROWS:
            raise ValueError(row)
        self.row = row
        self.cfg = MODEL_ROWS[row]
        if self.cfg["kind"] == "wan":
            self.ex = WanVideoAllBlocks(WAN_SPECS["wan21_1p3b"], task="mass", device=device)
        else:
            from mass_probe.features.wow_backbone import WOW_SPECS

            spec = WOW_SPECS["wow_1p3b" if self.cfg["y_mode"] == "mask0" else "wow_1p3b_i2v"]
            assert spec.y_mode == self.cfg["y_mode"]
            self.ex = _wow_class()(spec, task="mass", device=device)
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
            if self.cfg["kind"] == "wan":
                feats = ex.features_from_video_latents(latents, [int(t)])
            else:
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
