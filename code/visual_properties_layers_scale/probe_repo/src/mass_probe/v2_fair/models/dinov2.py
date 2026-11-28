"""DINOv2 ViT-L/14 (LVD-142M).

Same as v1 (v1 features/moge2_adapter.Dinov2ControlBackbone, scripts/53):
* architecture code = the DINOv2 hub implementation shipped with MoGe (MoGe @74fbce0, same commit as v1; source cloned into
  $DATA_ROOT/cache/v2f_third_party/MoGe and added read-only to sys.path); ``dinov2_vitl14(pretrained=False)`` then strict-load
  dinov2_vitl14_pretrain.pth (= v1 torch.hub URL, sha256 d5383ea8...);
* RGB: letterbox to square then PIL BICUBIC resize (v1 scripts/53 ``_load_square_pil_and_mask``); ImageNet mean/std;
* layer representation = ``get_intermediate_layers(n=[l-1...], return_class_token=True, norm=True)`` (last layer = v1 "idx23, norm");
* all fp32, no autocast (same as v1).
Geometry (v2): mass 252 letterbox (18x18, same as v1); material 504 letterbox (v1 used short side 504 keeping the aspect ratio).
"""

from __future__ import annotations

import sys
from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import ROOT, ModelSpec, candidate_layers, layer_key

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_L = 24
MOGE_SRC = ROOT / "cache" / "v2f_third_party" / "MoGe"
CKPT = ROOT / "cache" / "torch" / "hub" / "checkpoints" / "dinov2_vitl14_pretrain.pth"

SPECS: Dict[str, ModelSpec] = {
    "dinov2_vitl14": ModelSpec(
        name="dinov2_vitl14",
        family="dinov2",
        input_side=252,
        material_side=504,
        positions=tuple(layer_key(l) for l in candidate_layers(_L)),
        noise_grid=None,
        precision="fp32 weights, no autocast, fp32 outputs",
        weights_dir=str(CKPT),
        env="diffusion_encoder",
        resize="pil_bicubic",
        batch_size=32,
        batch_size_material=16,
        model_dtype="float32",
        autocast_dtype=None,
        extra={
            "num_layers": _L,
            "patch_size": 14,
            "approx_params_m": 304.4,
            "normalize": "ImageNet mean/std",
            "source": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth (= torch.hub dinov2_vitl14, LVD-142M)",
            "arch_code": "MoGe bundled moge.model.modules.dinov2 @74fbce054ebed49800de42d0ad0e83495065719a (v1 same)",
            "v1_weights_sha256": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
            "representation": "get_intermediate_layers(norm=True) patch tokens; cls = normed CLS",
        },
    )
}


class Dinov2Extractor:
    def __init__(self, spec: ModelSpec, device: str):
        import importlib

        if str(MOGE_SRC) not in sys.path:
            sys.path.insert(0, str(MOGE_SRC))
        hub = importlib.import_module("moge.model.modules.dinov2.hub.backbones")
        model = hub.dinov2_vitl14(pretrained=False)
        sd = torch.load(str(CKPT), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        self.device = torch.device(device)
        model = model.to(self.device).to(torch.float32).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        if len(model.blocks) != _L:
            raise RuntimeError(f"DINOv2 blocks {len(model.blocks)} != {_L}")
        self.spec = spec
        self.patch = 14
        self.layers = [int(p[1:]) for p in spec.positions]
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.last_globals: Dict[str, torch.Tensor] = {}

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if sigma not in (None, 0, 0.0):
            raise ValueError("DINOv2 is a noise-free encoder")
        x = (x.to(self.device, torch.float32) - self.mean) / self.std
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        with torch.inference_mode():
            feats = self.model.get_intermediate_layers(x, n=[l - 1 for l in self.layers], return_class_token=True, norm=True)
        out, glob = {}, {}
        for l, (patch, cls) in zip(self.layers, feats):
            patch = patch.to(torch.float32)
            cls = cls.to(torch.float32)
            out[layer_key(l)] = (patch.clone() if patch.is_inference() else patch).reshape(b, gh, gw, -1)
            glob[layer_key(l)] = cls.clone() if cls.is_inference() else cls
        self.last_globals = glob
        return out

    def describe(self):
        return {
            "family": "dinov2",
            "checkpoint": str(CKPT),
            "arch_code": str(MOGE_SRC),
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "positions": list(self.spec.positions),
            "has_registers": bool(getattr(self.model, "num_register_tokens", 0)),
        }


def build(spec: ModelSpec, device: str) -> Dinov2Extractor:
    return Dinov2Extractor(spec, device)
