"""(Original non-English docstring omitted in the public release.)"""

from __future__ import annotations

import warnings
from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

MOGE2_REV = "39c4d5e957afe587e04eec59dc2bcc3be5ecd968"
MOGE2_PT = base.HF_HUB_DIR / "models--Ruicheng--moge-2-vitl" / "snapshots" / MOGE2_REV / "model.pt"

SPECS = {
    "moge2_vitl": base.make_spec(
        name="moge2_vitl", family="moge2", input_side=252, num_layers=24,
        precision="fp32 权重、无 autocast", weights_dir=str(MOGE2_PT.parent), env="diffusion_encoder",
        material_side=504, resize="pil_bicubic", batch_size=32, batch_size_material=16,
        model_dtype="float32", autocast_dtype=None,
        extra={"v1_resize": "质量：letterbox 方形 PIL BICUBIC 到 252（v1 53:70-74），= pil_bicubic；材质 v1 短边 504 保纵横比，v2 letterbox 方形 504",
               "material_side_note": "材质边长取 v1 材质原生 504（待 review 裁定）",
               "patch_size": 14, "hf_id": f"Ruicheng/moge-2-vitl@{MOGE2_REV}", "moge_commit": "74fbce0"},
    ),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MoGe2Extractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        base.add_third_party_paths()
        from moge.model.v2 import MoGeModel

        pt = MOGE2_PT
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = MoGeModel.from_pretrained(str(pt))
        bad = [str(w.message) for w in caught if "encoder" in str(w.message) and "absent" in str(w.message)]
        if bad:
            raise RuntimeError(f"MoGe-2 编码器权重缺失：{bad[0][:300]}")
        model = model.to(self.device).to(torch.float32).eval().requires_grad_(False)
        self.model = model
        self.backbone = model.encoder.backbone
        self.patch = 14
        self.num_layers = len(self.backbone.blocks)
        self.embed_dim = int(model.encoder.dim_features)
        self.layer_idx = base.candidate_layer_numbers(self.num_layers)
        self.positions = [base.layer_pos_name(k) for k in self.layer_idx]
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.last_globals: dict[str, torch.Tensor] = {}
        self.meta.update(
            {
                "model_class": type(model).__name__,
                "backbone": "dinov2_vitl14（MoGe-2 微调）",
                "moge_intermediate_layers": list(model.encoder.intermediate_layers),
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "normalize": "ImageNet mean/std",
                "model_dtype": "float32",
                "autocast_dtype": None,
                "globals": "cls = 各层 DINOv2 CLS token（经同一 final norm；v1 末层 cls 同）",
                "positions": {
                    p: {"block_1based": k, "final_norm": True,
                        "def": f"get_intermediate_layers(n=[..{k - 1}..], norm=True) 的 block {k - 1} 输出（经 final LayerNorm，与 v1 L24 同取法）",
                        "dim": self.embed_dim}
                    for p, k in zip(self.positions, self.layer_idx)
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        feats = self.backbone.get_intermediate_layers(
            xn, n=[k - 1 for k in self.layer_idx], return_class_token=True, norm=True
        )
        out: dict[str, torch.Tensor] = {}
        self.last_globals = {}
        for p, (f, c) in zip(self.positions, feats):
            out[p] = f.to(torch.float32).reshape(b, gh, gw, self.embed_dim).contiguous()
            self.last_globals[p] = c.to(torch.float32).reshape(b, self.embed_dim).contiguous()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> MoGe2Extractor:
    return MoGe2Extractor(spec, device)
