"""MAE ViT-L/16 (facebook/vit-mae-large).

Same as v1 (v1 features/backbone_adapter.MaeBackbone, scripts/44_extract_abo_extra_encoders_features.py):
* ``ViTMAEModel``, mask_ratio=0, noise=arange (keeps all patches in row-major order), interpolate_pos_encoding=True;
* ImageNet mean/std; RGB resize = v1 build_rgb_transform (bilinear+antialias);
* layer representation = ``model.layernorm(hidden_states[l])`` (last layer = the last_hidden_state used by v1, post-LN); CLS = token 0 after the same LN;
* fp32 weights + bf16 autocast, fp32 output.
Geometry (v2): mass 256 letterbox (same as v1); material 512 letterbox (v1 used short side 512, the same geometry as DINOv3).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import MS_MODELS, ModelSpec, candidate_layers, layer_key

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_L = 24

SPECS: Dict[str, ModelSpec] = {
    "mae_vitl16": ModelSpec(
        name="mae_vitl16",
        family="mae",
        input_side=256,
        material_side=512,
        positions=tuple(layer_key(l) for l in candidate_layers(_L)),
        noise_grid=None,
        precision="fp32 weights + bf16 autocast, fp32 outputs",
        weights_dir=str(MS_MODELS / "facebook--vit-mae-large" / "snapshots" / "master"),
        env="diffusion_encoder",
        resize="tv_bilinear_aa",
        batch_size=32,
        batch_size_material=16,
        extra={
            "num_layers": _L,
            "patch_size": 16,
            "approx_params_m": 303.3,
            "normalize": "ImageNet mean/std",
            "hf_id": "facebook/vit-mae-large",
            "v1_weights_sha256": "28a019bd1842a7bdea1cfa9bb390047ad3fab82032cea2045873ca0399ca5a84",
            "v1_weights_file": "pytorch_model.bin",
            "representation": "model.layernorm(hidden_states[l]) patch tokens (mask_ratio=0, noise=arange); cls = LN token 0",
        },
    )
}


class MaeExtractor:
    def __init__(self, spec: ModelSpec, device: str):
        from transformers import ViTMAEModel

        self.spec = spec
        model = ViTMAEModel.from_pretrained(spec.weights_dir, local_files_only=True, dtype=torch.float32)
        model.config.mask_ratio = 0.0
        if hasattr(model, "embeddings"):
            model.embeddings.config.mask_ratio = 0.0
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        cfg = self.model.config
        if int(cfg.num_hidden_layers) != _L:
            raise RuntimeError(f"MAE num_hidden_layers {cfg.num_hidden_layers} != {_L}")
        self.patch = int(cfg.patch_size)
        self.layers = [int(p[1:]) for p in spec.positions]
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.last_globals: Dict[str, torch.Tensor] = {}

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if sigma not in (None, 0, 0.0):
            raise ValueError("MAE is a noise-free encoder")
        x = (x.to(self.device, torch.float32) - self.mean) / self.std
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        n = gh * gw
        noise = torch.arange(n, device=self.device, dtype=torch.float32).unsqueeze(0).expand(b, n).contiguous()
        out, glob = {}, {}
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            res = self.model(pixel_values=x, noise=noise, interpolate_pos_encoding=True, output_hidden_states=True)
            hs = res.hidden_states
            if len(hs) != _L + 1:
                raise RuntimeError(f"MAE returned {len(hs)} hidden states, expected {_L + 1}")
            normed = {l: self.model.layernorm(hs[l]) for l in self.layers}
            self._last_check = float((normed[_L].float() - res.last_hidden_state.float()).abs().max()) if _L in normed else None
        for l in self.layers:
            t = normed[l].to(torch.float32)
            t = t.clone() if t.is_inference() else t
            if t.shape[1] != n + 1:
                raise RuntimeError(f"MAE layer {l}: {t.shape[1]} tokens, expected {n + 1}")
            out[layer_key(l)] = t[:, 1:].reshape(b, gh, gw, -1)
            glob[layer_key(l)] = t[:, 0]
        self.last_globals = glob
        return out

    def describe(self):
        return {
            "family": "mae",
            "weights_dir": self.spec.weights_dir,
            "model_class": type(self.model).__name__,
            "mask_ratio": float(self.model.config.mask_ratio),
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "positions": list(self.spec.positions),
            "last_layer_ln_vs_last_hidden_state_max_abs": getattr(self, "_last_check", None),
        }


def build(spec: ModelSpec, device: str) -> MaeExtractor:
    return MaeExtractor(spec, device)
