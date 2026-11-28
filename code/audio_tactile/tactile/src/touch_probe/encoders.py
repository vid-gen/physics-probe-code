"""Frozen Sparsh DINO encoders (sparsh-dino-base / sparsh-dino-small).

Construction follows sparsh ``config/task/t1_force_estimation.yaml`` (model_encoder):
``tactile_ssl.model.vit_<size>(img_size=224, in_chans=6, pos_embed_fn="sinusoidal",
num_register_tokens=1)``; weights = HF safetensors, loaded with ``strict=True``.

Pooling (last layer, after final LayerNorm, i.e. ``forward_features`` outputs):
  * ``patch_mean``: mean over the 196 ``x_norm_patchtokens``
  * ``register``  : the single ``x_norm_regtokens`` token
(The model has no CLS token; ``get_intermediate_layers`` is NOT used because its slicing
assumes a CLS token and drops one extra patch.)
"""

from __future__ import annotations
import os

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
SPARSH_DIR = ROOT / "third_party" / "sparsh"


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    arch: str
    weights: Path
    dim: int


ENCODERS: dict[str, EncoderSpec] = {
    "sparsh-dino-base": EncoderSpec(
        "sparsh-dino-base",
        "vit_base",
        ROOT / "weights/sparsh/sparsh-dino-base/dino_vitbase.safetensors",
        768,
    ),
    "sparsh-dino-small": EncoderSpec(
        "sparsh-dino-small",
        "vit_small",
        ROOT / "weights/sparsh/sparsh-dino-small/dino_vitsmall.safetensors",
        384,
    ),
}

POOLS = ("patch_mean", "register")


def _import_sparsh_model():
    if str(SPARSH_DIR) not in sys.path:
        sys.path.insert(0, str(SPARSH_DIR))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm

    return tm


class SparshEncoder(torch.nn.Module):
    """Frozen Sparsh ViT returning both poolings."""

    def __init__(self, name: str, img_size: int = 224):
        super().__init__()
        if name not in ENCODERS:
            raise KeyError(f"unknown encoder {name}; choose from {list(ENCODERS)}")
        self.spec = ENCODERS[name]
        tm = _import_sparsh_model()
        self.backbone = getattr(tm, self.spec.arch)(
            img_size=img_size, in_chans=6, pos_embed_fn="sinusoidal", num_register_tokens=1
        )
        sd = load_file(str(self.spec.weights))
        res = self.backbone.load_state_dict(sd, strict=True)
        self.missing_keys = list(res.missing_keys)
        self.unexpected_keys = list(res.unexpected_keys)
        self.n_ckpt_tensors = len(sd)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def dim(self) -> int:
        return self.spec.dim

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone.forward_features(x)
        patch = out["x_norm_patchtokens"]
        reg = out["x_norm_regtokens"]
        return {"patch_mean": patch.mean(dim=1), "register": reg[:, 0]}


def load_encoder(name: str, device: str | torch.device = "cuda") -> SparshEncoder:
    enc = SparshEncoder(name)
    return enc.to(device).eval()
