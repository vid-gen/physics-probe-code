"""Frozen Sparsh MAE encoder (sparsh-mae-base, HF facebook/sparsh-mae-base).

The model config is *inferred from the safetensors keys and shapes* (see ``infer_config``) and
cross-checked against the sparsh configs (commit fee6a05):

  * ``config/experiment/mae_vit.yaml``  -> encoder ``tactile_ssl.model.vit_base``,
    in_chans 6, pos_embed_fn "sinusoidal" (pretraining img_size [320, 240])
  * ``config/experiment/downstream_task/force/digit_mae.yaml`` -> the t1 ``model_encoder``
    (``config/task/t1_force_estimation.yaml``: in_chans 6, sinusoidal, registers 1) is
    overridden with ``num_register_tokens: 0`` for MAE.

Construction: ``tactile_ssl.model.vit_<size>(img_size=224, in_chans=<inferred>,
pos_embed_fn=<inferred>, num_register_tokens=<inferred>, init_values=<1 if layerscale keys
else 0>)``; weights loaded with ``strict=True``.

Input: IN-main (6 channels ``[diff(k), diff(k-2)]``, 224x224) from ``touch_probe.preprocess``.

Pooling (last layer, after final LayerNorm = ``forward_features`` outputs):
  * ``patch_mean``: mean over the 196 ``x_norm_patchtokens`` (main)
  * ``register``  : the ``x_norm_regtokens`` token, only if the checkpoint has register tokens
The model has no CLS token.
"""

from __future__ import annotations
import os

import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
SPARSH_DIR = ROOT / "third_party" / "sparsh"
ENC_NAME = "sparsh-mae-base"
WEIGHTS = ROOT / "weights" / ENC_NAME / "mae_vitbase.safetensors"
IMG_SIZE = 224

_ARCH_BY_DIM = {192: "vit_tiny", 384: "vit_small", 768: "vit_base", 1024: "vit_large"}


@dataclass(frozen=True)
class InferredConfig:
    arch: str
    embed_dim: int
    depth: int
    in_chans: int
    patch_size: int
    num_register_tokens: int
    pos_embed_fn: str
    layerscale: bool
    has_cls_token: bool
    has_mask_token: bool
    n_tensors: int

    @property
    def pools(self) -> tuple[str, ...]:
        return ("patch_mean", "register") if self.num_register_tokens > 0 else ("patch_mean",)


def read_shapes(path: str | Path = WEIGHTS) -> dict[str, tuple[int, ...]]:
    with safe_open(str(path), framework="pt") as f:
        return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}


def infer_config(shapes: dict[str, tuple[int, ...]]) -> InferredConfig:
    """Infer ViT hyper-parameters from checkpoint key names and tensor shapes."""
    pe = shapes["patch_embed.proj.weight"]
    embed_dim, in_chans, ph, pw = pe
    if ph != pw:
        raise ValueError(f"non-square patch {pe}")
    blocks = {int(m.group(1)) for k in shapes if (m := re.match(r"blocks\.(\d+)\.", k))}
    depth = max(blocks) + 1
    if blocks != set(range(depth)):
        raise ValueError(f"non-contiguous block indices {sorted(blocks)}")
    nreg = shapes["register_tokens"][1] if "register_tokens" in shapes else 0
    if "pos_embed.frequency_bands" in shapes:
        pos = "sinusoidal"
    elif "pos_embed" in shapes:
        pos = "learned"
    else:
        raise ValueError("cannot determine positional embedding type")
    return InferredConfig(
        arch=_ARCH_BY_DIM[embed_dim],
        embed_dim=embed_dim,
        depth=depth,
        in_chans=in_chans,
        patch_size=ph,
        num_register_tokens=nreg,
        pos_embed_fn=pos,
        layerscale="blocks.0.ls1.gamma" in shapes,
        has_cls_token="cls_token" in shapes,
        has_mask_token=any(k.startswith("mask_token") for k in shapes),
        n_tensors=len(shapes),
    )


def _import_sparsh_model():
    if str(SPARSH_DIR) not in sys.path:
        sys.path.insert(0, str(SPARSH_DIR))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm

    return tm


class SparshMAEEncoder(torch.nn.Module):
    """Frozen Sparsh MAE ViT; returns ``{pool: [B, D]}`` for each pool in ``cfg.pools``."""

    def __init__(self, weights: str | Path = WEIGHTS, img_size: int = IMG_SIZE):
        super().__init__()
        self.cfg = infer_config(read_shapes(weights))
        if self.cfg.has_cls_token:
            raise ValueError("checkpoint has a cls_token; tactile_ssl ViT has none")
        tm = _import_sparsh_model()
        self.backbone = getattr(tm, self.cfg.arch)(
            img_size=img_size,
            patch_size=self.cfg.patch_size,
            in_chans=self.cfg.in_chans,
            pos_embed_fn=self.cfg.pos_embed_fn,
            num_register_tokens=self.cfg.num_register_tokens,
            init_values=1 if self.cfg.layerscale else 0,
        )
        sd = load_file(str(weights))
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
        return self.cfg.pools

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone.forward_features(x)
        res = {"patch_mean": out["x_norm_patchtokens"].mean(dim=1)}
        if self.cfg.num_register_tokens > 0:
            res["register"] = out["x_norm_regtokens"][:, 0]
        return res


def load_encoder(device: str | torch.device = "cuda") -> SparshMAEEncoder:
    return SparshMAEEncoder().to(device).eval()
