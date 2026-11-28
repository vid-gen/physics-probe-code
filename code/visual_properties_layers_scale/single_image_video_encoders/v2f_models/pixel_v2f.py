"""pixel_baselines low-level pixel baselines for the v2_fair single-image boards (paper_runs_20261105).

pixel_patch16 : tokens = raw RGB of each 16x16 patch ([0,1], flattened 16*16*3 = 768-d), same letterbox / side
                (mass 256 -> 16x16 grid, material 512 -> 32x32 grid, = DINOv3-L) and the same v2_fair object pooling
                as the model rows (mass: soft occupancy; material: hard 0.5 + fallback).
pixel_img32   : (mass136 only) one global token = whole letterboxed 256 image area-downsampled to 32x32x3 (3072-d,
                white background kept, so object silhouette / apparent size is visible). PCA variant is derived
                afterwards (T/A/bin/pca_store.py -> model pixel_img32_pca256).
No model, no noise; fp32.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from mass_probe.v2_fair.common import ModelSpec

SPECS: Dict[str, ModelSpec] = {
    "pixel_patch16": ModelSpec(name="pixel_patch16", family="pixel", input_side=256, material_side=512,
                               positions=("P16",), noise_grid=None, precision="fp32 raw RGB [0,1]",
                               weights_dir="none", env="diffusion_encoder", batch_size=64, batch_size_material=16,
                               extra={"exclude_from_invalid_union": True, "role": "pixel_baselines pixel baseline"}),
    "pixel_img32": ModelSpec(name="pixel_img32", family="pixel", input_side=256, positions=("G32",), noise_grid=None,
                             precision="fp32 raw RGB [0,1]", weights_dir="none", env="diffusion_encoder",
                             batch_size=64, extra={"tasks": ("mass136",), "role": "pixel_baselines pixel baseline (global)"}),
}


class PixelExtractor:
    def __init__(self, spec: ModelSpec, device: str):
        self.spec = spec
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.zeros(1, device=self.device)
        self.last_globals: Dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None):
        x = x.to(self.device, torch.float32)
        b, c, s, _ = x.shape
        if self.spec.name == "pixel_patch16":
            g = s // 16
            t = x.reshape(b, c, g, 16, g, 16).permute(0, 2, 4, 3, 5, 1).reshape(b, g, g, 16 * 16 * c)
            return {"P16": t}
        y = F.interpolate(x, size=(32, 32), mode="area")
        return {"G32": y.permute(0, 2, 3, 1).reshape(b, 1, 1, 32 * 32 * c)}

    def describe(self):
        return {"family": "pixel", "name": self.spec.name}


def build(spec: ModelSpec, device: str) -> PixelExtractor:
    return PixelExtractor(spec, device)
