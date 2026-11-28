"""Frozen TVL tactile encoder (ViT-Base, ``tvl_enc_vitb.pth``) + TVL tactile preprocessing.

Upstream: github.com/Max-Fu/tvl @ f489503 (third_party/tvl); weights: HF
mlfu7/Touch-Vision-Language-Models ``ckpt/tvl_enc/tvl_enc_vitb.pth``.
Full provenance (file + line numbers) is in outputs/setup_tvl-vitb/input_convention.md.

Model (tvl_enc/tvl.py L42-47, main_pretrain.py L309, checkpoint ``args``):
  ``timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=768,
  global_pool="avg", drop_rate=0.0, drop_path_rate=0.0)``;
  num_classes = OpenCLIP ViT-L-14 ``clip.transformer.width`` = 768 (common_latent_dim=None).
  With global_pool="avg", timm uses ``norm = Identity`` and ``fc_norm = LayerNorm``.
  The checkpoint ``model`` dict holds 152 ``tactile_encoder.*`` tensors + ``logit_scale``;
  ``logit_scale`` (contrastive temperature) is dropped, the 152 tensors load with strict=True.

Poolings returned by :meth:`TVLTactileEncoder.forward` (all 768-d, fp32):
  * ``cls``        : token 0 of ``forward_features`` (last block output; no final norm because
                     ``norm`` is Identity for global_pool="avg").  NOT the official TVL output.
  * ``patch_mean`` : ``forward_head(x, pre_logits=True)`` = fc_norm(mean of the 196 patch
                     tokens) -- the official TVL pooled feature before the projection head.
  * ``head``       : ``head(patch_mean)`` = the official TVL tactile embedding (CLIP latent
                     space), before the L2 normalisation done in TVL.forward (tvl.py L115-117).

Inputs (all -> float32 [3, 224, 224]):
  * IN-official    : raw RCT frame (640x480 RGB) -> tacvis.load_tactile_data with the default
                     TAC_PREPROCESS, i.e. tac_padding (zero-pad to square, rotate +90 deg =
                     counter-clockwise) -> Resize(224) -> ToTensor -> Normalize(TAC_MEAN, TAC_STD).
                     Identical to what the RCT paper's TVL overlay (RCTDataset) feeds TVL.
  * IN-diff        : preprocess.diff_image(frame, bg) (Sparsh diff, +0.5 offset, rotated to
                     portrait 480x640) -> the same TVL transform (tac_padding + TAC_PREPROCESS).
  * IN-officialrot : (supplementary) preprocess.rotate_crop(frame) (same portrait geometry as
                     IN-diff, no background subtraction) -> the same TVL transform.
"""

from __future__ import annotations
import os

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms

from touch_probe.preprocess import diff_image, read_frame_rgb, rotate_crop

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
TVL_DIR = ROOT / "third_party" / "tvl"
CKPT = ROOT / "weights/tvl-vitb/ckpt/tvl_enc/tvl_enc_vitb.pth"
CKPT_SHA256 = "8e9340b975a73843a134632e3b471a42dc04bf5bd8fd16e657555adee82634f9"

ENC_NAME = "tvl-vitb"
TACTILE_MODEL = "vit_base_patch16_224"
NUM_CLASSES = 768
DIM = 768
PREFIX = "tactile_encoder."

TAC_MEAN = np.array([0.29174602047139075, 0.2971325588927249, 0.2910404549605639])
TAC_STD = np.array([0.18764469044810236, 0.19467651810273057, 0.21871583397361818])

POOLS = ("cls", "patch_mean", "head")
MAIN_POOLS = ("cls", "patch_mean")
VARIANTS = ("inofficial", "indiff", "inofficialrot")
MAIN_VARIANTS = ("inofficial", "indiff")

TAC_PREPROCESS = transforms.Compose(
    [
        transforms.Resize(size=224),
        transforms.ToTensor(),
        transforms.Normalize(mean=TAC_MEAN, std=TAC_STD),
    ]
)


def tac_padding(tac: Image.Image) -> Image.Image:
    """== tacvis.tac_padding (tacvis.py L138-149) for PIL input: zero-pad to square, rotate +90."""
    tac_w, tac_h = tac.size
    hpad = int(np.clip(max(tac_h, tac_w) - tac_h, 0, np.inf) / 2)
    wpad = int(np.clip(max(tac_h, tac_w) - tac_w, 0, np.inf) / 2)
    tac = TF.pad(tac, [wpad, hpad])
    return TF.rotate(tac, 90)


def tvl_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> TVL tactile tensor float32 [3, 224, 224]."""
    if img_uint8.dtype != np.uint8 or img_uint8.ndim != 3 or img_uint8.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8, got {img_uint8.dtype} {img_uint8.shape}")
    x = TAC_PREPROCESS(tac_padding(Image.fromarray(img_uint8)))
    if tuple(x.shape) != (3, 224, 224):
        raise ValueError(f"unexpected TVL tensor shape {tuple(x.shape)}")
    return x


def make_inputs(
    frame_path: str | Path, bg: np.ndarray | None, variants=VARIANTS
) -> dict[str, torch.Tensor]:
    """All requested input variants for one frame (frame decoded once)."""
    frame = read_frame_rgb(frame_path)
    out: dict[str, torch.Tensor] = {}
    for v in variants:
        if v == "inofficial":
            out[v] = tvl_tensor(frame)
        elif v == "indiff":
            if bg is None:
                raise ValueError("indiff needs a background image")
            out[v] = tvl_tensor(diff_image(frame, bg))
        elif v == "inofficialrot":
            out[v] = tvl_tensor(rotate_crop(frame))
        else:
            raise KeyError(f"unknown variant {v}")
    return out


def load_tvl_state_dict(path: Path = CKPT) -> tuple[dict[str, torch.Tensor], dict]:
    """Tactile-encoder tensors (prefix stripped) + bookkeeping of everything dropped."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    model_sd = ck["model"]
    sd = {k[len(PREFIX) :]: v for k, v in model_sd.items() if k.startswith(PREFIX)}
    dropped = sorted(k for k in model_sd if not k.startswith(PREFIX))
    info = {
        "top_level_keys": sorted(ck.keys()),
        "top_level_keys_not_used": sorted(k for k in ck if k != "model"),
        "n_model_keys": len(model_sd),
        "n_tactile_keys": len(sd),
        "dropped_model_keys": dropped,
        "ckpt_epoch": int(ck.get("epoch", -1)),
        "ckpt_args": {
            k: getattr(ck["args"], k)
            for k in (
                "tactile_model",
                "common_latent_dim",
                "subtract_background",
                "drop_rate",
                "drop_path_rate",
                "datasets",
                "use_not_contact",
                "active_modality_names",
            )
            if hasattr(ck.get("args"), k)
        },
    }
    return sd, info


class TVLTactileEncoder(torch.nn.Module):
    """Frozen TVL tactile ViT-B returning cls / patch_mean / head poolings."""

    def __init__(self, ckpt: Path = CKPT):
        super().__init__()
        self.backbone = timm.create_model(
            TACTILE_MODEL,
            pretrained=False,
            num_classes=NUM_CLASSES,
            global_pool="avg",
            drop_rate=0.0,
            drop_path_rate=0.0,
        )
        sd, info = load_tvl_state_dict(ckpt)
        res = self.backbone.load_state_dict(sd, strict=True)
        self.missing_keys = list(res.missing_keys)
        self.unexpected_keys = list(res.unexpected_keys)
        self.ckpt_info = info
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def dim(self) -> int:
        return DIM

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(tokens, pre_logits=True)
        return {
            "cls": tokens[:, 0],
            "patch_mean": pooled,
            "head": self.backbone.head(pooled),
        }


def load_encoder(device: str | torch.device = "cuda") -> TVLTactileEncoder:
    return TVLTactileEncoder().to(device).eval()


@dataclass(frozen=True)
class FeatureFile:
    variant: str
    pool: str

    @property
    def name(self) -> str:
        return f"{ENC_NAME}_{self.variant}_{self.pool}.npy"
