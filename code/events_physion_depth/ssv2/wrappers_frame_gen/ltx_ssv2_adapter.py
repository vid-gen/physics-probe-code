"""SSv2 extra rows : SSv2 LTX-2.5 (ltx25_22b, video stream only) features with the generative SSv2 protocol (GEN table 8).

Same contract as ssv2_collision_probe/code/extract/cosmos_adapter.py (all blocks, sigma 0.255 / 0.671, ONE noise seed
1000, K=1, fp32 pooling, fp16 storage), with the LTX core of the IntPhys/Genesis rows
(probe_repo/scripts/h3_ltx25/ltx/ltx25_core.py, read-only import):
  33 RGB frames [0,1] -> [-1,1] -> LTX video VAE (fp32, posterior mean) -> latent [1,128,5,12,12]
  (33 = 1 + 8*4; latent 0 <-> frame 0, latent k <-> frames 8k-7..8k)
  x_sigma = (1-sigma) x0 + sigma eps (frame-sequential CPU noise, seed 1000), t = 1000 sigma, empty-prompt context,
  bf16 weights; hooked outputs of all 48 transformer blocks (video tokens, before norm_out)
  per latent frame: spatial mean (global) and row-major 4x4 cell mean (12x12 tokens -> 3x3 per cell), fp32 -> fp16.
RoPE fps: effective fps of the 33-frame resampling = fps_src * 32 / (n_frames_src - 1) (same rule as the LTX
IntPhys row); set per clip through Adapter.fps before extract().
"""
from __future__ import annotations
import os

import sys

import numpy as np
import torch

LTX_DIR = os.path.join(os.environ.get("PROBE_REPO", "probe_repo"), "scripts/h3_ltx25/ltx")
TIMESTEPS = (255, 671)
NOISE_SEEDS = (1000,)


class Adapter:
    def __init__(self, row: str, device: str = "cuda", frames: int = 33) -> None:
        if row != "ltx25_22b":
            raise ValueError(row)
        if frames != 33:
            raise ValueError("LTX SSv2 row uses the 33-frame cache")
        if LTX_DIR not in sys.path:
            sys.path.insert(0, LTX_DIR)
        import ltx25_core as LC
        from mass_probe.intphys.video_io import pool_grid4, pool_time
        self.LC, self._pool_time, self._pool_grid4 = LC, pool_time, pool_grid4
        self.row, self.frames = row, frames
        self.core = LC.LTXVideoCore(device=device, blocks=None, noise_seeds=NOISE_SEEDS)
        self.device = self.core.device
        self.layers = [f"blocks.{i}" for i in range(self.core.n_blocks)]
        self.sigmas = [f"t{t}" for t in TIMESTEPS]
        self.dim = int(self.core.hidden_dim)
        self.t_lat = LC.latent_num_frames(frames)
        if self.dim != 4096 or self.core.n_blocks != 48 or self.t_lat != 5:
            raise RuntimeError((self.dim, self.core.n_blocks, self.t_lat))
        self.fps = None

    @torch.no_grad()
    def extract(self, x01: torch.Tensor) -> dict:
        if tuple(x01.shape) != (self.frames, 3, 384, 384) or x01.dtype != torch.float32:
            raise ValueError(f"expected float32 (33,3,384,384), got {tuple(x01.shape)} {x01.dtype}")
        if self.fps is None:
            raise RuntimeError("set Adapter.fps per clip")
        core = self.core
        video = x01.permute(1, 0, 2, 3)[None].to(self.device, torch.float32) * 2.0 - 1.0
        lat = core.encode_video(video)
        del video
        _b, _c, f, h, w = lat.shape
        if (f, h, w) != (5, 12, 12):
            raise ValueError(f"latent {tuple(lat.shape)}")
        eps = core.noise_video(tuple(lat.shape[1:]))
        L, S = len(self.layers), len(TIMESTEPS)
        gf = np.empty((L, S, f, self.dim), np.float16)
        gg = np.empty((L, S, f, 16, self.dim), np.float16)
        for si, t in enumerate(TIMESTEPS):
            s = t / 1000.0
            x_in = core.add_noise(lat, eps, s)
            toks = core.forward_tokens(x_in.contiguous(), s, fps=float(self.fps))
            core.last_velocity = None
            del x_in
            for li in range(L):
                raw = toks.pop(li)
                if tuple(raw.shape) != (1, f * h * w, self.dim):
                    raise ValueError(f"block {li} token shape {tuple(raw.shape)}")
                z = raw.float().mean(dim=0).reshape(f, h, w, self.dim)
                del raw
                gf[li, si] = self._pool_time(z).to("cpu", torch.float16).numpy()
                gg[li, si] = self._pool_grid4(z).to("cpu", torch.float16).numpy()
                del z
            if toks:
                raise ValueError(f"unexpected blocks {list(toks)}")
        return {"feat_global": gf, "feat_grid4": gg}

    def describe(self) -> dict:
        d = dict(self.core.describe())
        d.update(row=self.row, layers=self.layers, sigmas=self.sigmas, dim=self.dim, timesteps=list(TIMESTEPS),
                 sigma_values=[t / 1000 for t in TIMESTEPS], noise_seeds=list(NOISE_SEEDS), K=1,
                 input_shape=[self.frames, 3, 384, 384], latent_shape=[1, 128, self.t_lat, 12, 12],
                 temporal_groups=self.LC.latent_frame_groups(self.frames),
                 rope_fps="fps_src*32/(n_frames_src-1) per clip",
                 pooling="fp32 per-latent-frame spatial global / row-major 4x4 cell means; save fp16",
                 adapter_version="ssv2-ltx-C-v1")
        return d
