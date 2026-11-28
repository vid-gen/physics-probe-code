"""SAM ViT-H image encoder (facebook/sam-vit-huge).

Same as v1 (v1 features/backbone_adapter.SamVisionTower):
* ``SamVisionModel``, input 1024x1024, patch 16 -> 64x64 grid;
* layer representation = pre-neck block output ``hidden_states[l]`` ([B,64,64,1280], no extra norm; last layer L32 = v1 main representation);
* normalisation = SAM processor rescale 1/255 + ImageNet mean/std; fp32 weights + bf16 autocast, fp32 output;
* no CLS: no last_globals (both mass and material additionally store the whole-image patch mean "mean").
Geometry (v2, protocol fix): both mass and material use a **centred white-background letterbox to 1024** (v1 used the processor's "long side 1024 + bottom-right zero padding", and mass was not letterboxed);
RGB resize tv_bilinear_aa (SAM processor resample=2 bilinear). Candidate layers {8,16,24,32} are exactly the outputs of the 4 global-attention blocks of ViT-H.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import MS_MODELS, ModelSpec, candidate_layers, layer_key

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_L = 32

SPECS: Dict[str, ModelSpec] = {
    "sam_vith": ModelSpec(
        name="sam_vith",
        family="sam_vith",
        input_side=1024,
        material_side=1024,
        positions=tuple(layer_key(l) for l in candidate_layers(_L)),
        noise_grid=None,
        precision="fp32 weights + bf16 autocast, fp32 outputs",
        weights_dir=str(MS_MODELS / "facebook--sam-vit-huge" / "snapshots" / "master"),
        env="diffusion_encoder",
        resize="tv_bilinear_aa",
        batch_size=4,
        batch_size_material=4,
        extra={
            "num_layers": _L,
            "patch_size": 16,
            "approx_params_m": 637.0,
            "normalize": "rescale 1/255 + ImageNet mean/std (SAM processor)",
            "hf_id": "facebook/sam-vit-huge",
            "v1_weights_sha256": "edfb0462392541fca9af44ff039bfb32dbd0c939997f3abb77a26e23af7afd7c",
            "v1_weights_file": "model.safetensors",
            "representation": "pre-neck block output hidden_states[l] (no norm), 1280-d; no CLS",
            "global_attn_blocks_1based": [8, 16, 24, 32],
        },
    )
}


class SamVitHExtractor:
    def __init__(self, spec: ModelSpec, device: str):
        from transformers import SamVisionModel

        self.spec = spec
        model = SamVisionModel.from_pretrained(spec.weights_dir, local_files_only=True, dtype=torch.float32)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        vcfg = getattr(self.model.config, "vision_config", self.model.config)
        if int(vcfg.num_hidden_layers) != _L:
            raise RuntimeError(f"SAM num_hidden_layers {vcfg.num_hidden_layers} != {_L}")
        self.native = int(vcfg.image_size)
        self.layers = [int(p[1:]) for p in spec.positions]
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.last_globals: Dict[str, torch.Tensor] = {}

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if sigma not in (None, 0, 0.0):
            raise ValueError("SAM is a noise-free encoder")
        if x.shape[-1] != self.native or x.shape[-2] != self.native:
            raise ValueError(f"SAM expects {self.native}x{self.native} input, got {tuple(x.shape[-2:])}")
        x = (x.to(self.device, torch.float32) - self.mean) / self.std
        out = {}
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            res = self.model(pixel_values=x, output_hidden_states=True)
            hs = res.hidden_states
            if len(hs) != _L + 1:
                raise RuntimeError(f"SAM returned {len(hs)} hidden states, expected {_L + 1}")
            for l in self.layers:
                t = hs[l].to(torch.float32)
                out[layer_key(l)] = t.clone() if t.is_inference() else t
        for k, t in out.items():
            if t.dim() != 4 or t.shape[-1] != 1280:
                raise RuntimeError(f"SAM {k}: unexpected shape {tuple(t.shape)}")
        self.last_globals = {}
        return out

    def describe(self):
        return {
            "family": "sam_vith",
            "weights_dir": self.spec.weights_dir,
            "model_class": type(self.model).__name__,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "positions": list(self.spec.positions),
            "geometry": "centred white letterbox to 1024 (v2); v1 used processor longest-edge-1024 + bottom-right zero pad",
        }


def build(spec: ModelSpec, device: str) -> SamVitHExtractor:
    return SamVitHExtractor(spec, device)
