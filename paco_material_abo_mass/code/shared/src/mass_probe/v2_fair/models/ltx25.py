"""LTX-2.5 22B dev (non-distilled) video stream, single-frame (T=1) mode (protocol v2_fair).

Same noise protocol as the wan21_1p3b row (:class:`noise.NoisyLatentExtractor`): the sigma grid is used directly,
x_sigma = (1-sigma) x0 + sigma eps, K=4 seeds 1000..1003 (for sigma>0, one internal B*K batched forward, then the
feature maps are averaged over K), sigma=0 is a single noiseless forward; input (x01-0.5)/0.5 in [-1,1].
Only the model layer differs: single frame -> LTX VAE (fp32, per-channel normalised posterior mean, 8x temporal /
32x spatial) -> latent [128,1,S/32,S/32] -> video-stream-only 22B transformer (bf16, official VideoLatentTools
positions + first-frame keyframes_mask, cached empty-prompt context, audio=None) -> video tokens output by
``transformer_blocks[d-1]`` (before norm_out).
Candidate positions are aligned to wan's L6..L30/30 by relative depth: L10/L19/L29/L38/L48 (48 layers). The token
grid is 32x (256 -> 8x8, 512 -> 16x16; wan is 16x), recorded as a declared deviation.

The model core is in ``scripts/h3_ltx25/ltx/ltx25_core.py`` (the heavy dependency ltx_core is only imported inside
build(); this module only does lightweight top-level imports, so ``registry.list_models()`` in other envs is
unaffected). env: ltx25_probe.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "ltx25"
POSITIONS = ("L10", "L19", "L29", "L38", "L48")
CORE_DIR = Path(__file__).resolve().parents[4] / "scripts" / "h3_ltx25" / "ltx"
_TRANSFORMER = (os.path.join(os.environ.get("MODEL_ROOT", ""), "hub/models--Lightricks--LTX-2.5/snapshots/")
                + "49b093a39c19169a8a81721dcc541e07e945232f/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors")
_PRECISION = ("transformer bf16 weights + bf16 activations (official, no autocast); LTX VAE encoder fp32 "
              "(per-channel normalised posterior mean); empty prompt via official PromptEncoder (Gemma-4-12B + "
              "connector, cached [1,1024,4096] bf16), no CFG; audio=None; single frame T=1")


def _spec_kwargs() -> Dict[str, Any]:
    kw = dict(common_spec_kwargs())
    kw["env"] = "ltx25_probe"
    return kw


SPECS: Dict[str, ModelSpec] = {
    "ltx25_22b": ModelSpec(
        name="ltx25_22b", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_TRANSFORMER,
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype=None,
        extra={
            "repo_id": "Lightricks/LTX-2.5 @ 49b093a3 (split pack, dev non-distilled transformer)",
            "approx_params_m": 13100.0,
            "arch": "ltx2", "frames": "single frame T=1 (1 latent frame, keyframes_mask on all tokens)",
            "timestep_input": "sigma (model-internal x1000), no shift",
            "token_stride_px": 32,
            "rope_fps": 24.0,
            "exclude_from_invalid_union": True,
            "core": "scripts/h3_ltx25/ltx/ltx25_core.py",
        },
        **_spec_kwargs(),
    ),
}


class _CoreShim:
    """v1-style object expected by :class:`NoisyLatentExtractor` (encode / _forward / add_noise / describe / device)."""

    def __init__(self, core, positions, fps: float) -> None:
        self.core = core
        self.positions = tuple(positions)
        self.block_of = {p: int(p[1:]) - 1 for p in self.positions}
        self.fps = float(fps)
        self.autocast_dtype = None

    @property
    def device(self):
        return self.core.device

    def encode(self, x_m11):
        return self.core.encode(x_m11)

    def add_noise(self, x0, eps, t: int):
        return self.core.add_noise(x0, eps, float(t) / 1000.0)

    def _forward(self, x_in, t: int):
        """``{pos: [n, D, gh, gw]}`` (latent frame 0) for integer key t = 1000 sigma."""
        maps = self.core.forward_maps(x_in, float(t) / 1000.0, fps=self.fps)
        return {p: maps[self.block_of[p]][:, :, 0] for p in self.positions}

    def describe(self) -> Dict[str, Any]:
        d = dict(self.core.describe())
        d["positions"] = list(self.positions)
        d["position_to_block"] = dict(self.block_of)
        d["rope_fps"] = self.fps
        return d


class LTX25Extractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0", tiny: bool = False,
                 positions: Optional[tuple] = None) -> None:
        super().__init__()
        if str(CORE_DIR) not in sys.path:
            sys.path.insert(0, str(CORE_DIR))
        import ltx25_core as core_mod

        self.spec = spec
        self.positions = tuple(positions or spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        blocks = core_mod.default_blocks_for_positions(self.positions)
        core = core_mod.LTXVideoCore(device=device, blocks=blocks, tiny=tiny, noise_seeds=self.noise_seeds)
        self.v1 = _CoreShim(core, self.positions, fps=float(spec.extra.get("rope_fps", core_mod.DEFAULT_FPS)))

    def set_compute_precision(self, mode: str) -> None:
        if mode != "bf16_autocast":
            raise ValueError("ltx25: only the official bf16 path is supported")
        self.compute_precision = mode


def build(spec: ModelSpec, device: str = "cuda:0") -> LTX25Extractor:
    return LTX25Extractor(spec, device)
