"""SSV2 Cosmos post-trained features; frozen reference weights and conditions."""
from __future__ import annotations

import numpy as np
import torch

from mass_probe.intphys.video_io import pool_grid4, pool_time
from mass_probe.features.wan_backbone import wan_latent_frame_groups
from mass_probe.v2_fair.models.noise import flow_noisy


TIMESTEPS = (255, 671)
NOISE_SEEDS = (1000,)


class Adapter:
    """A fixed-length RGB clip -> all 28 blocks, two sigmas, one noise seed."""

    def __init__(self, row: str, device: str = "cuda", frames: int = 33) -> None:
        if row != "cosmos25_2b_post":
            raise ValueError(f"unsupported Cosmos row {row!r}")
        if type(frames) is not int or frames < 1 or (frames - 1) % 4:
            raise ValueError("Cosmos frames must be a positive integer of the form 1+4k")
        from mass_probe.features.cosmos_backbone import COSMOS_SPECS, CosmosVideoFeatureExtractor

        self.row = row
        self.frames = frames
        self.input_shape = (frames, 3, 384, 384)
        self.latent_frames = 1 + (frames - 1) // 4
        self.latent_shape = (1, 16, self.latent_frames, 48, 48)
        self.token_grid = (self.latent_frames, 24, 24)
        self.noise_seeds = NOISE_SEEDS
        self.ex = CosmosVideoFeatureExtractor(
            COSMOS_SPECS["cosmos25_2b"], task="mass", device=device,
            noise_seeds=self.noise_seeds,
        )
        self.device = self.ex.device
        self.layers = [f"blocks.{i}" for i in range(28)]
        self.sigmas = [f"t{t}" for t in TIMESTEPS]
        self.dim = int(self.ex.hidden_dim)
        if self.dim != 2048 or len(self.ex.denoiser.transformer_blocks) != 28:
            raise RuntimeError("Cosmos must have 28 blocks and 2048 channels")
        if tuple(self.ex.noise_seeds) != self.noise_seeds:
            raise RuntimeError("Cosmos backbone did not accept the K=1 noise protocol")

        for handle in self.ex._hooks:
            handle.remove()
        self.ex._hooks.clear()
        self.ex._captured.clear()
        self._pooled: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._active = False
        for layer, block in zip(self.layers, self.ex.denoiser.transformer_blocks):
            self.ex._hooks.append(block.register_forward_hook(self._make_pool_hook(layer)))

    def _make_pool_hook(self, layer: str):
        def hook(_module, _inputs, output) -> None:
            if not self._active:
                raise RuntimeError("Cosmos pooling hook called outside extract")
            f, h, w = self.token_grid
            expected = (1, f * h * w, self.dim)
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != expected:
                raise ValueError(f"{layer} token shape {getattr(output, 'shape', None)} != {expected}")
            if layer in self._pooled:
                raise RuntimeError(f"Cosmos block {layer} ran twice in one forward")
            z = output.detach().float().mean(dim=0).reshape(f, h, w, self.dim)
            self._pooled[layer] = (pool_time(z), pool_grid4(z))
        return hook

    def _validate_input(self, x01: torch.Tensor) -> None:
        if not isinstance(x01, torch.Tensor) or tuple(x01.shape) != self.input_shape:
            raise ValueError(f"expected float32 RGB {self.input_shape}, got {getattr(x01, 'shape', None)}")
        if x01.dtype != torch.float32:
            raise TypeError(f"expected float32 input, got {x01.dtype}")
        if not bool(torch.isfinite(x01).all()) or not bool(((x01 >= 0) & (x01 <= 1)).all()):
            raise ValueError("input RGB must be finite and in [0,1]")

    @torch.no_grad()
    def extract(self, x01: torch.Tensor) -> dict[str, np.ndarray]:
        self._validate_input(x01)
        video = ((x01.to(self.device, torch.float32) - 0.5) / 0.5).permute(1, 0, 2, 3)[None].contiguous()
        latents = self.ex.encode_video(video)
        del video
        if tuple(latents.shape) != self.latent_shape:
            raise ValueError(f"Cosmos latent shape {tuple(latents.shape)} != {self.latent_shape}")
        eps = self.ex.noise_video(tuple(latents.shape[1:]))
        if tuple(eps.shape) != self.latent_shape:
            raise ValueError(f"Cosmos K=1 noise shape {tuple(eps.shape)} != {self.latent_shape}")
        global_features = np.empty((28, 2, self.latent_frames, self.dim), dtype=np.float16)
        grid_features = np.empty((28, 2, self.latent_frames, 16, self.dim), dtype=np.float16)
        try:
            self._active = True
            for si, t in enumerate(TIMESTEPS):
                self._pooled.clear()
                self.ex._captured.clear()
                xt = flow_noisy(latents, eps, t / 1000.0).contiguous()
                prediction = self.ex.velocity(xt, t / 1000.0)
                if tuple(prediction.shape) != self.latent_shape:
                    raise ValueError(f"unexpected Cosmos output {tuple(prediction.shape)}")
                del prediction, xt
                if set(self._pooled) != set(self.layers):
                    raise RuntimeError("Cosmos hooks did not capture every block")
                for li, layer in enumerate(self.layers):
                    g, q = self._pooled.pop(layer)
                    global_features[li, si] = g.to(device="cpu", dtype=torch.float16).numpy()
                    grid_features[li, si] = q.to(device="cpu", dtype=torch.float16).numpy()
        finally:
            self._active = False
            self._pooled.clear()
            self.ex._captured.clear()
        return {"feat_global": global_features, "feat_grid4": grid_features}

    def describe(self) -> dict:
        description = dict(self.ex.describe())
        description.update(
            row=self.row, name=self.row, reference_row="cosmos25_2b",
            layers=list(self.layers), positions=list(self.layers),
            sigmas=list(self.sigmas), dim=self.dim, timesteps=list(TIMESTEPS),
            sigma_values=[t / 1000.0 for t in TIMESTEPS],
            input_shape=list(self.input_shape), latent_shape=list(self.latent_shape),
            token_grid=list(self.token_grid), noise_seeds=list(self.noise_seeds), K=1,
            temporal_groups=wan_latent_frame_groups(self.frames),
            noise_source="frame-sequential CPU draws from seed1000 only, cached across clips",
            joint_forward=f"{self.frames} RGB frames -> {self.latent_frames} joint latent frames; batch K=1 for each selected sigma",
            hook="all transformer_blocks[0..27] outputs before norm_out; pool immediately",
            pooling="fp32 seed mean then per-frame spatial global / row-major 4x4 cell means; save fp16",
            dtype="VAE fp32; transformer bf16 weights/autocast; pooling fp32; features fp16",
            adapter_version="ssv2-v1",
        )
        return description

    def close(self) -> None:
        self._active = False
        self._pooled.clear()
        self.ex._captured.clear()
        self.ex.close()
