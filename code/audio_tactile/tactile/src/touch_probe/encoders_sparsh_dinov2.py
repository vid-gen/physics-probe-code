"""Frozen Sparsh DINOv2 encoder (sparsh-dinov2-base), IN-main input.

Weights: HF ``facebook/sparsh-dinov2-base`` ``dinov2_vitbase.safetensors``
(revision d682d6ed7d27118db3d3bc4e9c28b86f61e777ec, sha256 82757e36...a83c), stored at
``weights/sparsh-dinov2-base/``.

Architecture is inferred from the safetensors key names / shapes (``infer_config``) and must
agree with the sparsh configs (commit fee6a05):
  * ``config/task/t1_force_estimation.yaml`` model_encoder:
    ``tactile_ssl.model.vit_base(img_size=224, in_chans=6, pos_embed_fn="sinusoidal",
    num_register_tokens=1)``
  * ``config/model/dinov2_vit.yaml`` encoder: ``init_values: 1e-5`` (LayerScale present),
    ``num_register_tokens: 1``, ``patch_size: 16``.
The checkpoint additionally contains one tensor that no module of the sparsh code at fee6a05
defines: ``masktoken`` [1, 1, 768] (the DINOv2/iBOT mask token of the training-time model; the
official downstream loader ``SLModule.load_encoder`` uses ``strict=False`` and silently drops it).
To load with ``strict=True`` and empty missing/unexpected keys, ``build_backbone`` registers a
parameter ``masktoken`` of the same shape on the ViT.  It is never read by ``forward_features``
(masks=None): ``tests/test_sparsh_dinov2.py`` checks that outputs are bit-identical to the plain
``vit_base`` loaded (strict=True) with ``masktoken`` removed, and invariant to its value.

Pooling (last layer, after the final LayerNorm, i.e. ``forward_features`` outputs):
  * ``patch_mean``: mean over the 196 ``x_norm_patchtokens``  (main)
  * ``register``  : the single ``x_norm_regtokens`` token
The model has no CLS token (``get_intermediate_layers`` is not used; its slicing assumes CLS).
Input: IN-main 6-channel ``[diff(frame_k), diff(frame_{k-2})]`` 224x224 from
``touch_probe.preprocess.make_input`` (shared, unchanged).
"""

from __future__ import annotations
import os

import re
import sys
import warnings
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
SPARSH_DIR = ROOT / "third_party" / "sparsh"

NAME = "sparsh-dinov2-base"
WEIGHTS = ROOT / "weights" / NAME / "dinov2_vitbase.safetensors"
WEIGHTS_SHA256 = "82757e36c703f7d844a32b83eb04fa48ef7afe5029f4350814774e1a8372a83c"
HF_REPO = "facebook/sparsh-dinov2-base"
HF_REVISION = "d682d6ed7d27118db3d3bc4e9c28b86f61e777ec"
DIM = 768
IMG_SIZE = 224
POOLS = ("patch_mean", "register")
INIT_VALUES = 1e-5
EXTRA_CKPT_KEYS = ("masktoken",)


def _import_sparsh_model():
    if str(SPARSH_DIR) not in sys.path:
        sys.path.insert(0, str(SPARSH_DIR))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm

    return tm


def load_state_dict(path: Path = WEIGHTS) -> dict[str, torch.Tensor]:
    return load_file(str(path))


def infer_config(sd: dict[str, torch.Tensor]) -> dict:
    """Infer ViT hyper-parameters from checkpoint key names and tensor shapes."""
    pe = sd["patch_embed.proj.weight"]
    embed_dim, in_chans, ph, pw = (int(v) for v in pe.shape)
    blocks = {int(m.group(1)) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k))}
    depth = max(blocks) + 1
    if sorted(blocks) != list(range(depth)):
        raise ValueError(f"non-contiguous block indices {sorted(blocks)}")
    if "pos_embed.frequency_bands" in sd:
        pos_embed_fn = "sinusoidal"
    elif "pos_embed" in sd:
        pos_embed_fn = "learned"
    else:
        raise ValueError("no positional embedding in checkpoint")
    n_reg = int(sd["register_tokens"].shape[1]) if "register_tokens" in sd else 0
    cfg = {
        "embed_dim": embed_dim,
        "in_chans": in_chans,
        "patch_size": ph,
        "patch_size_w": pw,
        "depth": depth,
        "mlp_hidden_dim": int(sd["blocks.0.mlp.fc1.weight"].shape[0]),
        "mlp_ratio": sd["blocks.0.mlp.fc1.weight"].shape[0] / embed_dim,
        "qkv_out_dim": int(sd["blocks.0.attn.qkv.weight"].shape[0]),
        "qkv_bias": "blocks.0.attn.qkv.bias" in sd,
        "pos_embed_fn": pos_embed_fn,
        "num_register_tokens": n_reg,
        "has_cls_token": "cls_token" in sd,
        "layerscale": all(f"blocks.{i}.ls1.gamma" in sd and f"blocks.{i}.ls2.gamma" in sd
                          for i in range(depth)),
        "ffn": "mlp" if "blocks.0.mlp.fc1.weight" in sd else "other",
        "extra_keys_present": [k for k in EXTRA_CKPT_KEYS if k in sd],
        "n_tensors": len(sd),
    }
    if pos_embed_fn == "sinusoidal":
        cfg["frequency_bands_shape"] = list(sd["pos_embed.frequency_bands"].shape)
    return cfg


EXPECTED_CONFIG = {
    "embed_dim": 768,
    "in_chans": 6,
    "patch_size": 16,
    "patch_size_w": 16,
    "depth": 12,
    "mlp_hidden_dim": 3072,
    "qkv_out_dim": 3 * 768,
    "qkv_bias": True,
    "pos_embed_fn": "sinusoidal",
    "num_register_tokens": 1,
    "has_cls_token": False,
    "layerscale": True,
    "ffn": "mlp",
}


def check_config(cfg: dict) -> None:
    bad = {k: (cfg.get(k), v) for k, v in EXPECTED_CONFIG.items() if cfg.get(k) != v}
    if bad:
        raise ValueError(f"checkpoint config differs from vit_base/t1 model_encoder: {bad}")


def build_backbone(
    sd: dict[str, torch.Tensor] | None = None, with_masktoken: bool = True
) -> tuple[torch.nn.Module, dict]:
    """Build ``tactile_ssl.model.vit_base`` from the inferred config and load strict=True.

    with_masktoken=True : register a ``masktoken`` parameter so that every checkpoint tensor is
                          loaded (missing = unexpected = []).
    with_masktoken=False: plain ``vit_base``; ``masktoken`` is popped from the state dict first
                          (used only to cross-check that it does not affect the output).
    """
    tm = _import_sparsh_model()
    sd = dict(load_state_dict() if sd is None else sd)
    cfg = infer_config(sd)
    check_config(cfg)
    backbone = tm.vit_base(
        img_size=IMG_SIZE,
        patch_size=cfg["patch_size"],
        in_chans=cfg["in_chans"],
        pos_embed_fn=cfg["pos_embed_fn"],
        num_register_tokens=cfg["num_register_tokens"],
        init_values=INIT_VALUES,
    )
    if with_masktoken:
        if "masktoken" in sd:
            backbone.masktoken = torch.nn.Parameter(torch.zeros_like(sd["masktoken"]))
    else:
        sd.pop("masktoken", None)
    res = backbone.load_state_dict(sd, strict=True)
    info = {
        "config": cfg,
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "n_loaded_tensors": len(sd),
        "with_masktoken": with_masktoken,
    }
    return backbone, info


class SparshDinov2Encoder(torch.nn.Module):
    """Frozen sparsh-dinov2-base returning both poolings ({pool: [B, 768]})."""

    name = NAME

    def __init__(self, with_masktoken: bool = True, sd: dict[str, torch.Tensor] | None = None):
        super().__init__()
        self.backbone, self.load_info = build_backbone(sd, with_masktoken=with_masktoken)
        self.missing_keys = self.load_info["missing_keys"]
        self.unexpected_keys = self.load_info["unexpected_keys"]
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def dim(self) -> int:
        return DIM

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone.forward_features(x)
        patch = out["x_norm_patchtokens"]
        reg = out["x_norm_regtokens"]
        return {"patch_mean": patch.mean(dim=1), "register": reg[:, 0]}


def load_encoder(device: str | torch.device = "cuda", with_masktoken: bool = True):
    return SparshDinov2Encoder(with_masktoken=with_masktoken).to(device).eval()
