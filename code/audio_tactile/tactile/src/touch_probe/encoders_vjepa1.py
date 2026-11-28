"""S2: V-JEPA (v1) ViT-L/16 official checkpoint (dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar).

Construction / image protocol exactly as jepa ``evals/image_classification_frozen/eval.py::init_model``
with ``configs/evals/vitl16_in1k.yaml``: vit_large(img_size=224, patch_size=16, num_frames=16,
tubelet_size=2, uniform_power=True, use_sdpa=True); image [B,3,224,224] is repeated to 16 frames
(``unsqueeze(2).repeat(1,1,16,1,1)``); weights = checkpoint['target_encoder'] with 'module.' and
'backbone.' prefixes stripped, loaded strict=True.
Feature = mean over all 8x14x14 = 1568 tokens (no CLS) of ``norm(block_k output)`` (``out_layers``
mechanism of the official ViT, which applies the final norm to each requested block).
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import torch

JEPA_DIR = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/third_party_b/jepa"))
CKPT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/weights/vjepa1-vitl16/vitl16.pth.tar"))
FRAMES = 16


class VJEPA1Encoder(torch.nn.Module):
    def __init__(self, layers: tuple[int, ...] = (6, 12, 18, 24), ckpt: Path = CKPT):
        super().__init__()
        if str(JEPA_DIR) not in sys.path:
            sys.path.insert(0, str(JEPA_DIR))
        import src.models.vision_transformer as vit

        self.layers = tuple(layers)
        self.backbone = vit.vit_large(img_size=224, patch_size=16, num_frames=FRAMES, tubelet_size=2,
                                      uniform_power=True, use_sdpa=True,
                                      out_layers=[k - 1 for k in self.layers])
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        sd = ck["target_encoder"]
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        res = self.backbone.load_state_dict(sd, strict=True)
        self.missing_keys, self.unexpected_keys = list(res.missing_keys), list(res.unexpected_keys)
        self.ckpt_epoch = ck.get("epoch")
        del ck
        self.n_blocks = len(self.backbone.blocks)
        self.dim = 1024
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        v = x.unsqueeze(2).repeat(1, 1, FRAMES, 1, 1)
        outs = self.backbone(v)
        assert len(outs) == len(self.layers)
        return {f"L{k}": o.mean(dim=1) for k, o in zip(self.layers, outs)}
