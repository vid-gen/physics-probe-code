"""S2: T3-large (Transferable Tactile Transformers; HF dataset alanz-mit/FoundationTactile,
``models/t3_large/encoders/digit.pth`` + ``models/t3_large/trunk.pth``; code github alanzjl/t3).

Architecture re-built from ``t3/models/encoder.py::ViTEncoder`` and ``t3/models/trunk.py::TransformerTrunk``
(same timm ``Block``; no T3 package import): DIGIT encoder = patch_embed(16) + CLS + learned pos_embed
(197 tokens) + 6 timm Blocks (LayerNorm eps 1e-6, qkv_bias) — the released DIGIT encoder has 6 blocks
(paper Table 1 lists L_enc=3); trunk = 9 timm Blocks (nn.LayerNorm default eps) + final norm
(pooling 'none' as in configs/network/pretrain2.yaml). D=1024, heads H=8 (paper Table 1, T3-large;
head count is not stored in the weights). mlp_ratio 4. Weights loaded strict=True.
Pre-training II of T3 used material / textile labels (ObjectFolder-real, Yuan'18), not RCT.
Official preprocessing (``t3/data_loader.py`` eval branch): PIL RGB -> Resize(256, bilinear,
antialias) -> CenterCrop(224) -> ToTensor -> Normalize(dataset mean/std). The official per-dataset
norm is computed from sampled images of that dataset (``dataset_preproc/calculate_normalization.py``);
for RCT we compute it from a fixed random sample of RCT frames (label-free), stored in the manifest.
Features: ``cls`` = norm(trunk out)[:, 0] (what the T3 classification decoders consume);
``patch_mean`` = norm(trunk out)[:, 1:].mean.
"""

from __future__ import annotations
import os

from functools import partial
from pathlib import Path

import torch
from timm.layers import PatchEmbed
from timm.models.vision_transformer import Block
from torch import nn
from torchvision import transforms

WDIR = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/weights/t3-large/models/t3_large"))
D, HEADS, L_ENC, L_TRU = 1024, 8, 6, 9


def official_tf(mean, std):
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        nl = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=D)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, D))
        self.blocks = nn.ModuleList([Block(D, HEADS, 4.0, qkv_bias=True, norm_layer=nl) for _ in range(L_ENC)])

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return x


class _Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(D, HEADS, 4.0, qkv_bias=True, norm_layer=nn.LayerNorm) for _ in range(L_TRU)])
        self.norm = nn.LayerNorm(D)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class T3Encoder(nn.Module):
    def __init__(self, wdir: Path = WDIR):
        super().__init__()
        self.encoder, self.trunk = _Enc(), _Trunk()
        r1 = self.encoder.load_state_dict(torch.load(str(wdir / "encoders/digit.pth"), map_location="cpu", weights_only=True), strict=True)
        r2 = self.trunk.load_state_dict(torch.load(str(wdir / "trunk.pth"), map_location="cpu", weights_only=True), strict=True)
        self.missing_keys = list(r1.missing_keys) + list(r2.missing_keys)
        self.unexpected_keys = list(r1.unexpected_keys) + list(r2.unexpected_keys)
        for p in self.parameters():
            p.requires_grad_(False)
        self.dim = D
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(self.encoder(x))
        return {"cls": h[:, 0], "patch_mean": h[:, 1:].mean(dim=1)}
