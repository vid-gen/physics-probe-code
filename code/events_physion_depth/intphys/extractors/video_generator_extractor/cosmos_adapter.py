"""IntPhys Cosmos rows, reusing the frozen Genesis video implementation.

Instance-local block hooks reduce fp32 K-averaged tokens during the same
velocity forward used for surprise; the Genesis source and conditions are intact.
"""
from __future__ import annotations

import numpy as np
import torch

from mass_probe.features.wan_backbone import wan_latent_frame_groups
from mass_probe.intphys.video_io import pool_grid4, pool_time
from mass_probe.v2_fair.models.noise import NOISE_SEEDS, flow_noisy


MODEL_ROWS = ("cosmos25_2b", "cosmos25_2b_pre", "cosmos25_2b_act", "cosmos25_2b_policy")
TIMESTEPS = (0, 255, 671)
INPUT_SHAPE = (65, 3, 384, 384)
LATENT_SHAPE = (1, 16, 17, 48, 48)
TOKEN_GRID = (17, 24, 24)


class Adapter:
    """One frozen Cosmos row accepting a complete 65-frame RGB clip."""

    def __init__(self, row: str, device: str = "cuda:0") -> None:
        if row not in MODEL_ROWS:
            raise ValueError(f"unsupported Cosmos row {row!r}; expected one of {MODEL_ROWS}")
        from cosmos_genesis import CosmosGenesisExtractor

        self.row = row
        self.ex = CosmosGenesisExtractor(row, device=device)
        self.device = self.ex.device
        self.layers = [f"blocks.{i}" for i in range(28)]
        self.sigmas = [f"t{t}" for t in TIMESTEPS]
        self.dim = int(self.ex.hidden_dim)
        self.noise_seeds = tuple(self.ex.noise_seeds)
        if self.dim != 2048 or len(self.ex.denoiser.transformer_blocks) != 28:
            raise ValueError("Genesis Cosmos architecture differs from 28 blocks / 2048 channels")
        if self.noise_seeds != tuple(NOISE_SEEDS):
            raise ValueError(f"Genesis noise seeds {self.noise_seeds} != {NOISE_SEEDS}")

        for handle in self.ex._hooks:
            handle.remove()
        self.ex._hooks.clear()
        self.ex._captured.clear()
        self._pooled: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._active_batch: int | None = None
        for layer, block in zip(self.layers, self.ex.denoiser.transformer_blocks):
            self.ex._hooks.append(block.register_forward_hook(self._make_pool_hook(layer)))

    def _make_pool_hook(self, layer: str):
        def hook(_module, _inputs, output) -> None:
            if self._active_batch is None:
                raise RuntimeError("Cosmos pooling hook called outside Adapter.extract")
            f, gh, gw = TOKEN_GRID
            expected = (self._active_batch, f * gh * gw, self.dim)
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != expected:
                raise ValueError(f"{layer} token shape {getattr(output, 'shape', None)} != {expected}")
            if layer in self._pooled:
                raise RuntimeError(f"Cosmos block {layer} executed more than once in one forward")
            z = output.detach().float().mean(dim=0).reshape(f, gh, gw, self.dim)
            self._pooled[layer] = (pool_time(z), pool_grid4(z))

        return hook

    @staticmethod
    def _validate_input(x01: torch.Tensor) -> None:
        if not isinstance(x01, torch.Tensor) or tuple(x01.shape) != INPUT_SHAPE:
            raise ValueError(f"x01 must have shape {INPUT_SHAPE}, got {getattr(x01, 'shape', None)}")
        if not x01.is_floating_point():
            raise TypeError("x01 must be a floating-point RGB tensor in [0,1]")

    @torch.no_grad()
    def extract(self, x01: torch.Tensor) -> dict[str, np.ndarray]:
        self._validate_input(x01)
        video_m11 = ((x01.to(self.device, torch.float32) - 0.5) / 0.5).permute(1, 0, 2, 3)[None].contiguous()
        latents = self.ex.encode_video(video_m11)
        del video_m11
        if tuple(latents.shape) != LATENT_SHAPE:
            raise ValueError(f"Cosmos latent shape {tuple(latents.shape)} != {LATENT_SHAPE}")
        eps = self.ex.noise_video(tuple(latents.shape[1:]))
        if tuple(eps.shape) != (len(self.noise_seeds), *LATENT_SHAPE[1:]):
            raise ValueError(f"unexpected fixed noise shape {tuple(eps.shape)}")

        global_feat = np.empty((28, 3, 17, self.dim), dtype=np.float16)
        grid_feat = np.empty((28, 3, 17, 16, self.dim), dtype=np.float16)
        surprise = np.zeros((3, len(self.noise_seeds), 17), dtype=np.float32)
        try:
            for sigma_index, t in enumerate(TIMESTEPS):
                self._pooled.clear()
                self.ex._captured.clear()
                self._active_batch = 1 if t == 0 else len(self.noise_seeds)
                xt = latents if t == 0 else flow_noisy(latents, eps, t / 1000.0)
                prediction = self.ex.velocity(xt.contiguous(), t / 1000.0)
                if tuple(prediction.shape) != tuple(xt.shape):
                    raise ValueError(f"Cosmos velocity shape {tuple(prediction.shape)} != {tuple(xt.shape)}")
                if set(self._pooled) != set(self.layers):
                    raise RuntimeError(f"Cosmos block hooks incomplete: {list(self._pooled)}")
                if t > 0:
                    mse = (prediction.float() - (eps - latents)).square().mean(dim=(1, 3, 4))
                    surprise[sigma_index] = mse.cpu().numpy()
                    del mse
                del prediction, xt
                for layer_index, layer in enumerate(self.layers):
                    g, q = self._pooled.pop(layer)
                    global_feat[layer_index, sigma_index] = g.to(device="cpu", dtype=torch.float16).numpy()
                    grid_feat[layer_index, sigma_index] = q.to(device="cpu", dtype=torch.float16).numpy()
                    del g, q
        finally:
            self._active_batch = None
            self._pooled.clear()
            self.ex._captured.clear()
        return {"feat_global": global_feat, "feat_grid4": grid_feat, "surprise": surprise}

    def describe(self) -> dict:
        description = dict(self.ex.describe())
        description.update(
            row=self.row,
            layers=list(self.layers),
            sigmas=list(self.sigmas),
            dim=self.dim,
            timesteps=list(TIMESTEPS),
            input_shape=list(INPUT_SHAPE),
            latent_shape=list(LATENT_SHAPE),
            token_grid=list(TOKEN_GRID),
            temporal_groups=wan_latent_frame_groups(INPUT_SHAPE[0]),
            noise_seeds=list(self.noise_seeds),
            noise_source="Genesis noise_video: CPU generator per seed, frame-sequential draws, cached and shared across clips",
            forward_process="mass_probe.v2_fair.models.noise.flow_noisy: (1-sigma)*x0+sigma*epsilon; network timestep=sigma",
            joint_forward="65 RGB frames -> 17 latent frames jointly; K=4 batched at sigma>0; one noiseless forward at t0",
            hook="instance-local hooks on transformer_blocks[0..27] output before norm_out; fp32 K mean then pool immediately",
            pooling="fp32 token K mean, then per-latent-frame global and row-major 4x4 cell means; save fp16",
            surprise="fp32 MSE(pred_velocity, epsilon-x0), mean over C,H,W; [sigma,seed,latent_frame]; same forward as features",
            surprise_t0="four zero placeholders per latent frame; not measured; exclude t0 from surprise evaluation",
            adapter_version="T03-v1",
        )
        if self.row == "cosmos25_2b_act":
            description["action"] = (
                "Genesis velocity path unchanged: action MLP weights strictly loaded but action_embedder is not called; "
                "no action input or additional action conditioning for the video clip"
            )
        return description

    def close(self) -> None:
        self._active_batch = None
        self._pooled.clear()
        self.ex._captured.clear()
        self.ex.close()
