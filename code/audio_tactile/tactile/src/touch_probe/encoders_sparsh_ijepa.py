"""Frozen Sparsh I-JEPA encoder (sparsh-ijepa-base).

Weights: HF ``facebook/sparsh-ijepa-base`` ``ijepa_vitbase.safetensors`` (backbone only, the
I-JEPA *target* encoder, i.e. what sparsh ``SLModule.load_encoder`` selects via the
``target_encoder`` prefix for ``*jepa*`` encoders).

The ViT configuration is NOT hard-coded: :func:`infer_config` reads it from the safetensors key
names / shapes (in_chans, patch size, embed dim, depth, register tokens, pos-embed type,
layerscale) and the backbone is built with ``tactile_ssl.model.vit_<size>`` and loaded with
``strict=True``. Reference configs (sparsh commit fee6a05):
  * ``config/experiment/ijepa_vit.yaml``: encoder vit_base, img_size [320, 240], in_chans 6,
    pos_embed_fn sinusoidal, no ``num_register_tokens`` (-> default 0)
  * ``config/task/t1_force_estimation.yaml`` model_encoder: in_chans 6, sinusoidal,
    ``num_register_tokens: 1`` (the downstream loader uses ``strict=False``, so for a checkpoint
    without register tokens that token would stay randomly initialised there).
The register-token count used here is whatever the checkpoint contains (strict load).

Input: identical IN-main input as the Sparsh-DINO runs (``touch_probe.preprocess.make_input``:
6 channels [diff(k), diff(k-2)], 224x224); the sinusoidal pos-embed is computed for 224x224.

Pooling (last layer, after the final LayerNorm = ``forward_features`` outputs, the same tensor
``VisionTransformer.forward`` returns to the official downstream heads):
  * ``patch_mean``: mean over the 196 ``x_norm_patchtokens``
  * ``register``  : only if the checkpoint has register tokens (first register token)
"""

from __future__ import annotations
import os

import re
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
SPARSH_DIR = ROOT / "third_party" / "sparsh"
ENC_NAME = "sparsh-ijepa-base"
WEIGHTS = ROOT / "weights" / ENC_NAME / "ijepa_vitbase.safetensors"
IMG_SIZE = 224

_ARCH_BY_DIM = {
    192: ("vit_tiny", 12, 3),
    384: ("vit_small", 12, 6),
    768: ("vit_base", 12, 12),
    1024: ("vit_large", 24, 16),
}


@dataclass(frozen=True)
class InferredConfig:
    arch: str
    embed_dim: int
    depth: int
    patch_size: int
    in_chans: int
    num_register_tokens: int
    pos_embed_fn: str
    layerscale: bool
    has_cls_token: bool
    has_mask_token: bool
    n_tensors: int

    def to_dict(self) -> dict:
        return asdict(self)


def infer_config(sd: dict[str, torch.Tensor]) -> InferredConfig:
    """Infer the sparsh ViT hyper-parameters from a backbone state dict (keys w/o prefix)."""
    w = sd["patch_embed.proj.weight"]
    if w.ndim != 4 or w.shape[2] != w.shape[3]:
        raise ValueError(
            f"unexpected patch_embed.proj.weight shape {tuple(w.shape)} (video?)"
        )
    embed_dim, in_chans, patch = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    blocks = {int(m.group(1)) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k))}
    depth = max(blocks) + 1 if blocks else 0
    if blocks != set(range(depth)):
        raise ValueError(f"non-contiguous block indices {sorted(blocks)}")
    if embed_dim not in _ARCH_BY_DIM:
        raise ValueError(f"no sparsh constructor for embed_dim={embed_dim}")
    arch, arch_depth, _ = _ARCH_BY_DIM[embed_dim]
    if depth != arch_depth:
        raise ValueError(f"{arch} has depth {arch_depth}, checkpoint has {depth}")
    n_reg = int(sd["register_tokens"].shape[1]) if "register_tokens" in sd else 0
    if "pos_embed.frequency_bands" in sd:
        pos = "sinusoidal"
    elif "pos_embed" in sd:
        pos = "learned"
    else:
        raise ValueError("cannot determine pos-embed type (no pos_embed* key)")
    return InferredConfig(
        arch=arch,
        embed_dim=embed_dim,
        depth=depth,
        patch_size=patch,
        in_chans=in_chans,
        num_register_tokens=n_reg,
        pos_embed_fn=pos,
        layerscale="blocks.0.ls1.gamma" in sd,
        has_cls_token="cls_token" in sd,
        has_mask_token="mask_token" in sd,
        n_tensors=len(sd),
    )


def _import_sparsh_model():
    if str(SPARSH_DIR) not in sys.path:
        sys.path.insert(0, str(SPARSH_DIR))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm

    return tm


class SparshIJEPAEncoder(torch.nn.Module):
    """Frozen Sparsh I-JEPA ViT; forward returns {pool: [B, D]}."""

    name = ENC_NAME

    def __init__(self, weights: str | Path = WEIGHTS, img_size: int = IMG_SIZE):
        super().__init__()
        sd = load_file(str(weights))
        self.cfg = infer_config(sd)
        if self.cfg.has_cls_token or self.cfg.has_mask_token:
            raise ValueError(f"unsupported token layout: {self.cfg}")
        tm = _import_sparsh_model()
        kwargs = {
            "img_size": img_size,
            "patch_size": self.cfg.patch_size,
            "in_chans": self.cfg.in_chans,
            "pos_embed_fn": self.cfg.pos_embed_fn,
            "num_register_tokens": self.cfg.num_register_tokens,
        }
        if not self.cfg.layerscale:
            kwargs["init_values"] = None
        self.build_kwargs = {
            "constructor": f"tactile_ssl.model.{self.cfg.arch}",
            **kwargs,
        }
        self.backbone = getattr(tm, self.cfg.arch)(**kwargs)
        res = self.backbone.load_state_dict(sd, strict=True)
        self.missing_keys = list(res.missing_keys)
        self.unexpected_keys = list(res.unexpected_keys)
        self.n_ckpt_tensors = len(sd)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def dim(self) -> int:
        return self.cfg.embed_dim

    @property
    def pools(self) -> tuple[str, ...]:
        return (
            ("patch_mean", "register")
            if self.cfg.num_register_tokens > 0
            else ("patch_mean",)
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone.forward_features(x)
        res = {"patch_mean": out["x_norm_patchtokens"].mean(dim=1)}
        if self.cfg.num_register_tokens > 0:
            res["register"] = out["x_norm_regtokens"][:, 0]
        return res


def load_encoder(device: str | torch.device = "cuda") -> SparshIJEPAEncoder:
    return SparshIJEPAEncoder().to(device).eval()
