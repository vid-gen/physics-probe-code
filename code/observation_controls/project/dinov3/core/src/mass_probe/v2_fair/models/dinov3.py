"""DINOv3 ViT-S/B/L/H+/7B。

与 v1 一致（A-1_matrix；v1 scripts/36 + features/dinov3_adapter.py + material_pair/backbones.py）：
* 权重：modelscope facebook/dinov3-*-pretrain-lvd1689m（HF DINOv3ViTModel safetensors），sha256 见 v1 weights_manifest_backbone_comparison.json；
* 归一化 ImageNet mean/std；RGB 缩放 = v1 build_rgb_transform（uint8 上 bilinear+antialias）；
* 层表示 = v1 Dinov3FeatureExtractor：``model.norm(hidden_states[l])``（get_intermediate_layers norm=True 语义），
  CLS = 同层 norm 后的第 0 个 token；一次前向（output_hidden_states）取出全部候选层；
* 精度：fp32 权重 + bf16 autocast，输出 fp32（v1 默认）。7B 也用同一设定（v1 是否开 --bf16-weights 未能确认，见 S0 报告）。
几何（v2）：质量 256 letterbox（与 v1 相同）；材质 512 letterbox（v1 为短边 512 保持宽高比、不 letterbox）。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import MS_MODELS, ModelSpec, candidate_layers, layer_key

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_VARIANTS = {
    "dinov3_vits16": ("facebook--dinov3-vits16-pretrain-lvd1689m", 12, 21.6, 32, 32,
                      "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"),
    "dinov3_vitb16": ("facebook--dinov3-vitb16-pretrain-lvd1689m", 12, 85.7, 32, 32,
                      "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b"),
    "dinov3_vitl16": ("facebook--dinov3-vitl16-pretrain-lvd1689m", 24, 303.1, 32, 16,
                      "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"),
    "dinov3_vith16plus": ("facebook--dinov3-vith16plus-pretrain-lvd1689m", 32, 840.6, 24, 16,
                          "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"),
    "dinov3_vit7b16": ("facebook--dinov3-vit7b16-pretrain-lvd1689m", 40, 6716.0, 8, 8,
                       "ae26856def93bcf537202109c60ef76ca22d1f373dc85d2b68aeb6fe940c85fd"),
}

SPECS: Dict[str, ModelSpec] = {
    name: ModelSpec(
        name=name,
        family="dinov3",
        input_side=256,
        material_side=512,
        positions=tuple(layer_key(l) for l in candidate_layers(L)),
        noise_grid=None,
        precision="fp32 weights + bf16 autocast, fp32 outputs",
        weights_dir=str(MS_MODELS / d / "snapshots" / "master"),
        env="diffusion_encoder",
        resize="tv_bilinear_aa",
        batch_size=bm,
        batch_size_material=bmat,
        model_dtype="float32",
        autocast_dtype="bfloat16",
        extra={
            "num_layers": L,
            "patch_size": 16,
            "approx_params_m": p,
            "normalize": "ImageNet mean/std",
            "hf_id": "facebook/" + d.split("--", 1)[1],
            "v1_weights_sha256": sha,
            "representation": "model.norm(hidden_states[l]) patch tokens (4 registers removed); cls = normed token 0",
        },
    )
    for name, (d, L, p, bm, bmat, sha) in _VARIANTS.items()
}


class Dinov3Extractor:
    def __init__(self, spec: ModelSpec, device: str):
        from mass_probe.features.dinov3_adapter import Dinov3FeatureExtractor

        self.spec = spec
        self.layers = [int(p[1:]) for p in spec.positions]
        self.fx = Dinov3FeatureExtractor(
            spec.weights_dir,
            device=device,
            dtype=torch.bfloat16,
            layer_indices=[l - 1 for l in self.layers],
            model_dtype=torch.float32,
            output_dtype=torch.float32,
        )
        if self.fx.num_layers != spec.extra["num_layers"]:
            raise RuntimeError(f"{spec.name}: config num_layers {self.fx.num_layers} != spec {spec.extra['num_layers']}")
        self.device = self.fx.device
        self.patch = self.fx.patch_size
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.last_globals: Dict[str, torch.Tensor] = {}

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if sigma not in (None, 0, 0.0):
            raise ValueError("DINOv3 is a noise-free encoder")
        x = (x.to(self.device, torch.float32) - self.mean) / self.std
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        layers = self.fx.extract(x)
        out, glob = {}, {}
        for l, lt in zip(self.layers, layers):
            out[layer_key(l)] = lt.patch_tokens.reshape(b, gh, gw, -1)
            glob[layer_key(l)] = lt.cls_token
        self.last_globals = glob
        return out

    def describe(self):
        d = self.fx.describe()
        d.update({"family": "dinov3", "normalize": "ImageNet", "positions": list(self.spec.positions)})
        return d


def build(spec: ModelSpec, device: str) -> Dinov3Extractor:
    return Dinov3Extractor(spec, device)
