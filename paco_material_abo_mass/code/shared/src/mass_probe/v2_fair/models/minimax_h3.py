"""MiniMax-H3 (H3-Base-FL2VA, 33 B single-stream video+audio DiT) single-frame (T=1) row (protocol v2_fair).

Same task tables, letterbox geometry, sides (mass 256 /
material 512), sigma grid, K = 4 seeds 1000..1003, pooling and stores as the ``wan21_1p3b`` row (models/wan.py); only
the model layer differs.  The shared encoder lives in ``scripts/h3_ltx25/h3/h3_core.py`` (imported lazily in
``build`` so that ``registry.list_models()`` stays light):

single frame -> spatial-only key-frame VAE encode (official T = 1 path, 1 latent frame), fp32 posterior mean,
per-channel (z - mean) / std; pixels ImageNet-normalised; transformer bf16 weights (diffusers fp32-kept modules),
no autocast; 0 text rows (empty prompt), audio rows = fixed-seed randn at t_a = 0; network time t = 1 - sigma
(no shift); x_sigma = (1 - sigma) x0 + sigma eps; positions L10/L20/L30/L40/L50 (= wan's L6..L30 at the same
relative depths 0.2..1.0 of 50 blocks); token grid side/32 (8x8 at 256, 16x16 at 512; wan: side/16).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NOISE_SEEDS, SIGMA_GRID_MASS, common_spec_kwargs, fixed_noise, sigma_key_t

FAMILY = "minimax_h3"
POSITIONS = ("L10", "L20", "L30", "L40", "L50")
H3_SCRIPTS = Path(__file__).resolve().parents[4] / "scripts" / "h3_ltx25" / "h3"
_SNAP = (os.path.join(os.environ.get("MODEL_ROOT", ""), "hub/models--MiniMaxAI--MiniMax-H3/snapshots/")
         + "42ed227ee7df40d41602854ae760620d6eb651fe")
_PRECISION = ("transformer bf16 weights (diffusers fp32-kept proj/time/rope modules), no autocast; VAE encoder fp32 "
              "(posterior mean, per-channel normalised); 0 text rows (empty prompt); audio rows randn seed 7001 at "
              "t_a=0; single frame T=1 (spatial-only key-frame encode)")

SPECS: Dict[str, ModelSpec] = {
    "minimax_h3": ModelSpec(
        name="minimax_h3", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_SNAP,
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype=None,
        extra={
            "validity_position": "L50",
            "repo_id": "MiniMaxAI/MiniMax-H3@42ed227 (diffusers root transformer/ = t2va/fl2va partition, vae/)",
            "approx_params_m": 33123.0, "arch": "minimax_h3", "num_layers": 50, "hidden": 5376,
            "frames": "single frame T=1 (spatial-only key-frame VAE path, 1 latent frame)",
            "timestep_input": "t = 1 - sigma (t=1 clean, unscaled, no shift)",
            "token_stride_px": 32, "executor": "v2_fair",
            "deviation_vs_wan": "token grid side/32 (wan side/16); 0 text rows vs umT5 512 empty tokens; audio rows",
        },
        **common_spec_kwargs(),
    ),
}


def _core():
    if str(H3_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(H3_SCRIPTS))
    import h3_core

    return h3_core


class H3SingleFrameExtractor:
    """common.Extractor for MiniMax-H3 on single frames.

    ``extract(x01 [B,3,S,S], sigma, seed)`` -> ``{position: [B, S/32, S/32, 5376] fp32}`` (all positions from one
    forward).  sigma None/0: one noiseless forward; sigma > 0 with seed=None: one B*K forward over
    ``spec.noise_seeds`` with the fp32 maps averaged over K (``internal_k_average`` = the wan row's path);
    sigma > 0 with an int seed: that seed only.  Noise per seed = ``noise.fixed_noise((24,1,h,w), seed)`` shared by
    all images (= frame 0 of the frame-sequential clip noise).  The VAE latents are cached per input batch.
    """

    kind = "flow"
    internal_k_average = True

    def __init__(self, spec: ModelSpec, device: str = "cuda:0", tiny: bool = False, precompute_adaln: bool = False,
                 audio_rows: bool = True, encoder: Any = None) -> None:
        import torch

        core = _core()
        self.spec = spec
        self.positions: Tuple[str, ...] = tuple(spec.positions)
        self.noise_seeds: Tuple[int, ...] = tuple(spec.noise_seeds)
        self.core = core
        self.enc = encoder if encoder is not None else core.H3Encoder(
            device=device, tiny=tiny, precompute_adaln=precompute_adaln, audio_rows=audio_rows,
            noise_seeds=self.noise_seeds)
        self.blocks = [int(p[1:]) - 1 for p in self.positions]
        if max(self.blocks) >= self.enc.n_blocks:
            raise ValueError(f"positions {self.positions} exceed {self.enc.n_blocks} blocks")
        self.device = self.enc.device
        self.last_globals: Dict[str, Any] = {}
        self._lat_src: Optional[torch.Tensor] = None
        self._lat: Optional[torch.Tensor] = None
        self._noise_cache: Dict[Tuple, torch.Tensor] = {}
        self.n_vae_encodes = 0
        self.n_forwards = 0

    def _latents(self, x01):
        import torch

        x01 = x01.to(self.device, torch.float32)
        if self._lat_src is not None and self._lat_src.shape == x01.shape and torch.equal(self._lat_src, x01):
            return self._lat
        lat = self.enc.encode(x01[:, :, None])
        self.n_vae_encodes += 1
        self._lat_src, self._lat = x01.clone(), lat
        return lat

    def _noise(self, shape, seed):
        key = (tuple(int(v) for v in shape), int(seed))
        if key not in self._noise_cache:
            self._noise_cache[key] = fixed_noise(shape, seed).to(self.device)
        return self._noise_cache[key]

    def maps(self, x01, sigma: Optional[float] = None, seed: Optional[int] = None):
        """{position: [B, C, gh, gw] fp32} (v1 layout)."""
        import torch

        with torch.no_grad():
            lat = self._latents(x01)
            b = lat.shape[0]
            shape = tuple(lat.shape[1:])
            s = 0.0 if sigma is None else float(sigma)
            sigma_key_t(s)
            if s == 0.0:
                x_in, k = lat, 1
            elif seed is not None:
                x_in, k = (1.0 - s) * lat + s * self._noise(shape, seed).expand_as(lat), 1
            else:
                k = len(self.noise_seeds)
                eps = torch.cat([self._noise(shape, sd) for sd in self.noise_seeds], 0)
                x_in = ((1.0 - s) * lat[:, None] + s * eps[None]).reshape(b * k, *shape)
            r = self.enc.forward(x_in.contiguous(), s, 1, blocks=self.blocks, k_group=k, collect=True)
            self.n_forwards += 1
            return {p: r["maps"][i][:, :, 0] for p, i in zip(self.positions, self.blocks)}

    def extract(self, x, sigma: Optional[float] = None, seed: Optional[int] = None):
        import torch

        feats = self.maps(x, sigma=sigma, seed=seed)
        return {p: feats[p].permute(0, 2, 3, 1).contiguous().to(torch.float32) for p in self.positions}

    def describe(self) -> Dict[str, Any]:
        d = dict(self.enc.describe())
        d.update({
            "v2_wrapper": f"{type(self).__module__}.{type(self).__name__} (scripts/h3_ltx25/h3/h3_core.H3Encoder)",
            "positions": list(self.positions), "blocks_0based": self.blocks,
            "noise_kind": "flow", "noise_seeds": list(self.noise_seeds),
            "noise_draw": "per seed: torch.Generator(cpu).manual_seed(seed); randn((1,24,1,h,w)) shared across images",
            "sigma_to_key_t": {f"{s:.3f}": sigma_key_t(s) for s in SIGMA_GRID_MASS},
            "forward_process": "flow x_sigma = (1-sigma) x0 + sigma eps; network t = 1 - sigma",
            "internal_k_average": True, "input_normalisation": "x01 -> ImageNet mean/std (VAE input)",
            "frames": "T=1 key-frame (spatial-only) VAE encode, 1 latent frame, 1-frame layout (N_a = 2 per channel)",
        })
        return d


def build(spec: ModelSpec, device: str = "cuda:0") -> H3SingleFrameExtractor:
    return H3SingleFrameExtractor(spec, device, tiny=bool(spec.extra.get("tiny", False)))
