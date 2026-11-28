"""Fake model for tests (small random ViT; module name starts with "_", so the registry does not register it).

For the 00_extract end-to-end smoke test: ``--model mass_probe.v2_fair.models._fake:fake_vit_tiny`` (noise-free)
and ``--model mass_probe.v2_fair.models._fake:fake_vit_noisy`` (sigma grid + K noise draws, mimicking the diffusion interface).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from mass_probe.v2_fair.common import ModelSpec, candidate_layers, layer_key

_L = 6
SPECS: Dict[str, ModelSpec] = {
    "fake_vit_tiny": ModelSpec(
        name="fake_vit_tiny", family="_fake", input_side=64, material_side=96,
        positions=tuple(layer_key(l) for l in candidate_layers(_L)), precision="fp32", batch_size=8,
    ),
    "fake_vit_noisy": ModelSpec(
        name="fake_vit_noisy", family="_fake", input_side=64, material_side=96,
        positions=("L03", "L06"), noise_grid=(0.0, 0.5), noise_grid_material=(0.25,), noise_k=2, noise_seeds=(1000, 1001),
        precision="fp32", batch_size=8,
    ),
    "fake_vit_noisy_ik": ModelSpec(
        name="fake_vit_noisy_ik", family="_fake", input_side=64, material_side=96,
        positions=("L03", "L06"), noise_grid=(0.0, 0.5), noise_grid_material=(0.25,), noise_k=2, noise_seeds=(1000, 1001),
        precision="fp32", batch_size=8, extra={"internal_k_average": True},
    ),
}


class _FakeViT(torch.nn.Module):
    def __init__(self, dim: int = 32, depth: int = _L, patch: int = 16):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.patch = patch
        self.embed = torch.nn.Conv2d(3, dim, patch, patch)
        self.cls = torch.nn.Parameter(torch.randn(1, 1, dim, generator=g))
        self.blocks = torch.nn.ModuleList(
            [torch.nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True, dropout=0.0) for _ in range(depth)]
        )
        self.norm = torch.nn.LayerNorm(dim)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


class FakeExtractor:
    def __init__(self, spec: ModelSpec, device: str):
        self.spec = spec
        self.device = torch.device(device)
        self.model = _FakeViT().to(self.device).eval()
        self.last_globals: Dict[str, torch.Tensor] = {}
        self.internal_k_average = bool(spec.extra.get("internal_k_average", False))

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if self.internal_k_average and sigma and seed is None:
            outs = [self.extract(x, sigma, s) for s in self.spec.noise_seeds[: self.spec.noise_k]]
            self.last_globals = {}
            return {k: sum(o[k] for o in outs) / len(outs) for k in outs[0]}
        x = x.to(self.device, torch.float32)
        if sigma:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            x = x + float(sigma) * torch.randn((1,) + tuple(x.shape[1:]), generator=g).to(self.device)
        f = self.model.embed((x - 0.5) / 0.5)
        b, d, gh, gw = f.shape
        t = torch.cat([self.model.cls.expand(b, -1, -1), f.flatten(2).transpose(1, 2)], 1)
        out, glob = {}, {}
        want = {int(p[1:]) for p in self.spec.positions}
        for i, blk in enumerate(self.model.blocks, start=1):
            t = blk(t)
            if i in want:
                n = self.model.norm(t)
                out[layer_key(i)] = n[:, 1:].reshape(b, gh, gw, d).clone()
                glob[layer_key(i)] = n[:, 0].clone()
        self.last_globals = glob
        return out

    def describe(self):
        return {"family": "_fake", "note": "random tiny ViT for interface tests"}


def build(spec: ModelSpec, device: str) -> FakeExtractor:
    return FakeExtractor(spec, device)
