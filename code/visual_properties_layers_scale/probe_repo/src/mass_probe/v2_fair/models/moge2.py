"""v2_fair extractor: MoGe-2 ViT-L (geometry-finetuned DINOv2 ViT-L/14 backbone).

Correspondence with v1 (features/moge2_adapter.py MoGe2Backbone, scripts/53, 54):
* weights HF Ruicheng/moge-2-vitl@39c4d5e model.pt (sha256 3eefd4ab...), code moge.model.v2.MoGeModel from microsoft/MoGe@74fbce0
  (source in $DATA_ROOT/cache/v2f_third_party/MoGe, utils3d/einops in $DATA_ROOT/cache/v2f_pylib, added to sys.path at build time).
* all fp32, no autocast (v1 moge2_adapter.py:45 / scripts/54:73-75); ImageNet mean/std.
* v1 main representation = last item of ``encoder.backbone.get_intermediate_layers(n=[5,11,17,23], norm=True)`` (block 23 output after the final LayerNorm).
  v2 candidate layers = common.candidate_layers(24) = {6,12,18,24} -> 0-based [5,11,17,23], **exactly the 4 items returned by the same call**,
  all after the final norm (norm=True, same as v1 L24; DINOv2 get_intermediate_layers applies the norm to every returned layer),
  the meta records ``final_norm=True``.
* input: the square [0,1] tensor from common; side must be a multiple of 14 (v1 mass 252 -> 18x18).
"""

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
        precision="fp32 weights, no autocast", weights_dir=str(MOGE2_PT.parent), env="diffusion_encoder",
        material_side=504, resize="pil_bicubic", batch_size=32, batch_size_material=16,
        model_dtype="float32", autocast_dtype=None,
        extra={"v1_resize": "mass: letterbox square PIL BICUBIC to 252 (v1 53:70-74), = pil_bicubic; material v1 short side 504 keeping aspect ratio, v2 letterbox square 504",
               "material_side_note": "material side = v1 native material side 504",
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
            raise RuntimeError(f"MoGe-2 encoder weights missing: {bad[0][:300]}")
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
                "backbone": "dinov2_vitl14 (MoGe-2 finetuned)",
                "moge_intermediate_layers": list(model.encoder.intermediate_layers),
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "normalize": "ImageNet mean/std",
                "model_dtype": "float32",
                "autocast_dtype": None,
                "globals": "cls = DINOv2 CLS token of each layer (after the same final norm; same as the v1 last-layer cls)",
                "positions": {
                    p: {"block_1based": k, "final_norm": True,
                        "def": f"block {k - 1} output of get_intermediate_layers(n=[..{k - 1}..], norm=True) (after the final LayerNorm, same as v1 L24)",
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
