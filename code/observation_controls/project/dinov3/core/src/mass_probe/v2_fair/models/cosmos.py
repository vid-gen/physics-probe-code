"""Cosmos-Predict2.5-2B 单帧（T=1）Text2World 模式（协议 v2_fair；2026-11-02 新增文件，不改任何已有文件）。

与 ``wan.py``（wan21_1p3b 行）同一套 v2_fair 噪声/几何协议（:class:`noise.NoisyLatentExtractor`）：
输入 (x01-0.5)/0.5；Wan2.1 VAE fp32 posterior mean 按通道归一 → latent [16,1,S/8,S/8]；σ 网格直接用，
x_σ=(1-σ)x0+σε，K=4 种子 1000..1003（σ>0 内部 B·K 批前向后取 K 平均），σ=0 单次无噪前向。
模型层包住 v1 :class:`mass_probe.features.cosmos_backbone.CosmosFeatureExtractor`（只 import 复用，= v1 世界模型轮
单帧与 spins 行）：后训练检查点 81edfebe，Text2World（condition/padding mask 全 0），空 prompt Cosmos-Reason1 嵌入，
网络 timestep = σ（v1 cosmos_timestep），transformer bf16 + bf16 autocast；位置 L4/L7/L14/L21/L28（hook
transformer_blocks[d-1] 输出）；patch (1,2,2) → token 网格 stride 16（与 wan 相同）。
"""

from __future__ import annotations

from typing import Dict

import torch

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "cosmos"
POSITIONS = ("L4", "L7", "L14", "L21", "L28")
_PRECISION = ("transformer bf16 weights + bf16 autocast; Wan2.1 VAE fp32 (per-channel normalised posterior mean); "
              "Cosmos-Reason1 empty-string text embedding (bf16), no CFG; Text2World (condition/padding mask 0); single frame T=1")


def _weights() -> str:
    from mass_probe.features.cosmos_backbone import COSMOS_SPECS

    s = COSMOS_SPECS["cosmos25_2b"]
    return f"{s.weights_dir}/{s.ckpt}"


def _spec_kwargs():
    kw = dict(common_spec_kwargs())
    kw["env"] = "cosmos_probe"
    return kw


SPECS: Dict[str, ModelSpec] = {
    "cosmos25_2b": ModelSpec(
        name="cosmos25_2b", family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=_weights(),
        batch_size=8, batch_size_material=8, model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={
            "validity_position": "L28",
            "exclude_from_invalid_union": True,
            "repo_id": "nv-community/Cosmos-Predict2.5-2B base/post-trained/81edfebe (modelscope mirror)",
            "approx_params_m": 2059.2, "arch": "cosmos",
            "v1_backbone": "mass_probe.features.cosmos_backbone.CosmosFeatureExtractor",
            "frames": "single frame T=1", "timestep_input": "sigma (= v1 cosmos_timestep), no shift",
            "role": "world model row added to v2_fair (2026-11)",
        },
        **_spec_kwargs(),
    ),
}


class CosmosExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        from mass_probe.features.cosmos_backbone import COSMOS_SPECS, CosmosFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = CosmosFeatureExtractor(COSMOS_SPECS[spec.name], task="mass", device=device,
                                         autocast_dtype=torch.bfloat16, noise_seeds=self.noise_seeds)


def build(spec: ModelSpec, device: str = "cuda:0") -> CosmosExtractor:
    return CosmosExtractor(spec, device)
