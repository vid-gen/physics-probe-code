"""S2 control: randomly initialised Sparsh-DINO ViT-B (same architecture as sparsh-dino-base).

``torch.manual_seed(0)`` immediately before ``tactile_ssl.model.vit_base(img_size=224, in_chans=6,
pos_embed_fn="sinusoidal", num_register_tokens=1)`` (the constructor runs ``init_weights``: timm-style
trunc_normal(0.02) linear weights, register ~N(0, 1e-6)); no weights loaded. The resulting state dict is
saved once to weights/sparsh-dino-base-rand/ (sha256 in manifest) and re-loaded strict=True afterwards,
so every run uses identical parameters. Input = IN-main (6-channel, touch_probe.features.InMainDataset).
Feature: ``patch_mean`` over the 196 ``x_norm_patchtokens`` (same as encoders.SparshEncoder).
"""

from __future__ import annotations
import os

from pathlib import Path

import torch

from touch_probe.encoders import _import_sparsh_model

WFILE = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/weights/sparsh-dino-base-rand/vit_base_seed0_state_dict.pt"))


def build_backbone():
    tm = _import_sparsh_model()
    torch.manual_seed(0)
    return tm.vit_base(img_size=224, in_chans=6, pos_embed_fn="sinusoidal", num_register_tokens=1)


class RandSparshEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = build_backbone()
        if not WFILE.exists():
            WFILE.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.backbone.state_dict(), str(WFILE))
        sd = torch.load(str(WFILE), map_location="cpu", weights_only=True)
        res = self.backbone.load_state_dict(sd, strict=True)
        self.missing_keys, self.unexpected_keys = list(res.missing_keys), list(res.unexpected_keys)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.dim = 768
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"patch_mean": self.backbone.forward_features(x)["x_norm_patchtokens"].mean(dim=1)}
