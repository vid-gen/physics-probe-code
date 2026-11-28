"""LTX-2.5 22B dev（非蒸馏）视频流单帧（T=1）模式（协议 v2_fair；计划 h3_ltx25_plan_v1.0 §3/§9）。

与 wan21_1p3b 行同一套噪声协议（:class:`noise.NoisyLatentExtractor`）：σ 网格直接用，x_σ=(1-σ)x0+σε，K=4 种子
1000..1003（σ>0 内部 B·K 批前向后对特征图取 K 平均），σ=0 单次无噪前向；输入 (x01-0.5)/0.5 ∈ [-1,1]。
只换模型层：单帧 → LTX VAE（fp32，按通道归一化 posterior mean，8× 时间 / 32× 空间）→ latent [128,1,S/32,S/32]
→ 只建视频流的 22B transformer（bf16，官方 VideoLatentTools 位置 + 首帧 keyframes_mask，空 prompt 缓存上下文，
audio=None）→ ``transformer_blocks[d-1]`` 输出的视频 token（norm_out 之前）。
候选位置按相对深度对齐 wan 的 L6..L30/30：L10/L19/L29/L38/L48（48 层）。token 网格 32×（256 → 8×8，512 → 16×16，
wan 为 16×）记入偏差声明。

模型核心在 ``scripts/h3_ltx25/ltx/ltx25_core.py``（重依赖 ltx_core 只在 build() 里 import；本模块顶层只做轻量 import，
其它 env 里 ``registry.list_models()`` 不受影响）。env：ltx25_probe。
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
_TRANSFORMER = os.path.join(os.environ.get('DATA_ROOT', '.'), "cache/hf/hub/models--Lightricks--LTX-2.5/snapshots/"
                "49b093a39c19169a8a81721dcc541e07e945232f/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors")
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
