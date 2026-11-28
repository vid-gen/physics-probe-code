"""Frozen Sparsh V-JEPA base encoder (sparsh-vjepa-base) with its official 4-frame video input.

Input convention (details + file/line evidence: outputs/setup_sparsh-vjepa-base/input_convention.md):
  * sparsh ``config/experiment/downstream_task/{force,pose,slip}/digit_vjepa.yaml``:
    ``out_format: video``, ``num_frames: 4``, ``frame_stride: 2``, ``model_encoder.in_chans: 3``.
  * data classes (``PoseDataset._get_tactile_images`` downstream, ``VisionTactileBackboneDataset``
    pretraining): ``frames_concat_idx = [0, 2, 4, 6]``, frame for offset i is
    ``clip(k - i, 0, len - 1)`` (earliest frame repeated when the sequence is too short), each
    frame = ``load_sample_from_buf(frame, bg)`` (background diff, rotate, 4:3 crop) +
    ``Resize((320, 240)) + ToTensor``; clip = ``stack(dim=0).permute(1, 0, 2, 3)`` ->
    [C=3, T=4, H=320, W=240], T order = [k, k-2, k-4, k-6] (current frame FIRST); the HF model
    card states the same window [t, t-2, t-4, t-6]. (``VisionForceSlipDataset`` reassigns
    idx_sample inside its loop and effectively yields [k, k-2, k-6, k-12]; not followed.)
  * backbone = ``vit_base(img_size=[320, 240], in_chans=3, num_frames=4, tubelet_size=2,
    pos_embed_fn="sinusoidal", num_register_tokens=1)`` (``config/task/t1_force_estimation.yaml``
    model_encoder + digit_vjepa overrides); the safetensors keys confirm it
    (``patch_embed.proj.weight`` [768, 3, 2, 16, 16], ``pos_embed.frequency_bands`` [3, 128],
    ``register_tokens`` [1, 1, 768]); loaded with ``strict=True``.

In RCT, "frame k" = ``frame_idx`` k of a press sequence (z descending, 0 = first contact), so the
clip for index row k is frame_idx ``[k, k-2, k-4, k-6]`` clipped at 0.

Pooling (last layer, after final LayerNorm = ``forward_features``):
  * ``patch_mean``: mean over all 2 x 20 x 15 = 600 tubelet tokens (``x_norm_patchtokens``)
  * ``register``  : the single ``x_norm_regtokens`` token (secondary; its input embedding in the
    checkpoint is at init scale, std ~1e-6)
"""

from __future__ import annotations
import os

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

from touch_probe.preprocess import diff_image, read_background_rgb, read_frame_rgb

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
SPARSH_DIR = ROOT / "third_party" / "sparsh"

ENC_NAME = "sparsh-vjepa-base"
WEIGHTS = ROOT / "weights" / ENC_NAME / "vjepa_vitbase.safetensors"
WEIGHTS_SHA256 = "5507e71a55e83ab8d0d4e2b00dec0832f7d6831d191e67af9b43825de016e567"
IMG_SIZE = (320, 240)
NUM_FRAMES = 4
TUBELET = 2
FRAME_STRIDE = 2
PATCH = 16
IN_CHANS = 3
DIM = 768
N_TOKENS = (
    (NUM_FRAMES // TUBELET) * (IMG_SIZE[0] // PATCH) * (IMG_SIZE[1] // PATCH)
)
POOLS = ("patch_mean", "register")

_RESIZE_TO_TENSOR = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE[0], IMG_SIZE[1]), antialias=True),
        transforms.ToTensor(),
    ]
)


def clip_offsets(
    num_frames: int = NUM_FRAMES, stride: int = FRAME_STRIDE
) -> np.ndarray:
    """sparsh ``frames_concat_idx`` = arange(0, num_frames * stride, stride) = [0, 2, 4, 6]."""
    return np.arange(0, num_frames * stride, stride)


def clip_frame_indices(
    k: int, num_frames: int = NUM_FRAMES, stride: int = FRAME_STRIDE
) -> tuple[list[int], int]:
    """Clip frame_idx list in official tensor order [k, k-s, k-2s, k-3s] (clipped at 0).

    Returns (indices, n_padded) where n_padded = number of slots whose k - i*s < 0 and were
    therefore filled by repeating the earliest frame (frame_idx 0).
    """
    if k < 0:
        raise ValueError(f"frame_idx must be >= 0, got {k}")
    raw = [k - int(o) for o in clip_offsets(num_frames, stride)]
    return [max(r, 0) for r in raw], sum(r < 0 for r in raw)


def build_clip_index(
    index: pd.DataFrame, num_frames: int = NUM_FRAMES, stride: int = FRAME_STRIDE
) -> pd.DataFrame:
    """For each row of ``outputs/R1/features/index.parquet`` (same order), the 4 clip frames.

    Partners are looked up by (sequence_id, frame_idx) among the index rows themselves (the index
    holds every frame 0..n-1 of each usable sequence, dup_first_frame rows excluded).
    Adds columns ``clip_idx_{t}`` / ``clip_path_{t}`` (t = 0..3, tensor time order) and
    ``n_pad_frames``.
    """
    ix = index.reset_index(drop=True)
    fidx = ix["frame_idx"].astype(int).to_numpy()
    key = pd.Series(
        ix["frame_path"].to_numpy(),
        index=pd.MultiIndex.from_arrays([ix["sequence_id"].to_numpy(), fidx]),
    )
    if not key.index.is_unique:
        raise ValueError("(sequence_id, frame_idx) not unique in index")
    out = pd.DataFrame(
        {
            "feat_row": ix["feat_row"].to_numpy()
            if "feat_row" in ix
            else np.arange(len(ix)),
            "frame_id": ix["frame_id"].to_numpy(),
            "sequence_id": ix["sequence_id"].to_numpy(),
            "frame_idx": fidx,
            "background_path": ix["background_path"].to_numpy(),
        }
    )
    sel = [clip_frame_indices(int(k), num_frames, stride) for k in fidx]
    seq = ix["sequence_id"].to_numpy()
    for t in range(num_frames):
        idx_t = np.array([s[0][t] for s in sel], dtype=int)
        lookup = list(zip(seq, idx_t))
        missing = [lk for lk in lookup if lk not in key.index]
        if missing:
            raise ValueError(f"{len(missing)} clip frames missing, e.g. {missing[:3]}")
        out[f"clip_idx_{t}"] = idx_t
        out[f"clip_path_{t}"] = key.loc[lookup].to_numpy()
    out["n_pad_frames"] = np.array([s[1] for s in sel], dtype=int)
    return out


def to_model_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float32 [3, 320, 240] in [0, 1] (PIL Resize antialias + ToTensor)."""
    return _RESIZE_TO_TENSOR(Image.fromarray(img_uint8).convert("RGB"))


def frame_tensor(frame_path: str | Path, bg: np.ndarray) -> torch.Tensor:
    return to_model_tensor(diff_image(read_frame_rgb(frame_path), bg))


def make_clip(
    frame_paths: list[str | Path],
    bg_path: str | Path | None = None,
    bg: np.ndarray | None = None,
) -> torch.Tensor:
    """Official video input: frames in the given order -> float32 [3, T, 320, 240]."""
    if bg is None:
        if bg_path is None:
            raise ValueError("need bg or bg_path")
        bg = read_background_rgb(bg_path)
    imgs = [frame_tensor(p, bg) for p in frame_paths]
    return torch.stack(imgs, dim=0).permute(1, 0, 2, 3).contiguous()


def _import_sparsh_model():
    if str(SPARSH_DIR) not in sys.path:
        sys.path.insert(0, str(SPARSH_DIR))
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm

    return tm


def build_backbone():
    tm = _import_sparsh_model()
    return tm.vit_base(
        img_size=list(IMG_SIZE),
        in_chans=IN_CHANS,
        num_frames=NUM_FRAMES,
        tubelet_size=TUBELET,
        pos_embed_fn="sinusoidal",
        num_register_tokens=1,
    )


class SparshVJEPAEncoder(torch.nn.Module):
    """Frozen sparsh-vjepa-base; forward(x [B, 3, 4, 320, 240]) -> {patch_mean, register}."""

    def __init__(self, weights: str | Path = WEIGHTS):
        super().__init__()
        self.backbone = build_backbone()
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
        return DIM

    @torch.no_grad()
    def forward_tokens(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.dim() != 5 or tuple(x.shape[1:]) != (IN_CHANS, NUM_FRAMES, *IMG_SIZE):
            raise ValueError(f"expected [B, 3, 4, 320, 240], got {tuple(x.shape)}")
        return self.backbone.forward_features(x)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.forward_tokens(x)
        patch = out["x_norm_patchtokens"]
        reg = out["x_norm_regtokens"]
        return {"patch_mean": patch.mean(dim=1), "register": reg[:, 0]}


def load_encoder(device: str | torch.device = "cuda") -> SparshVJEPAEncoder:
    return SparshVJEPAEncoder().to(device).eval()
