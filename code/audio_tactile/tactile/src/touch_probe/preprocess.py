"""Sparsh DIGIT input preprocessing for RCT tactile frames (IN-main).

Faithful re-implementation of sparsh (commit fee6a05)
``tactile_ssl/data/digit/utils.py::load_sample_from_buf`` followed by
``get_resize_transform([224, 224])`` (``config/data/digit.yaml`` transforms: resize [224, 224],
no augmentation):

  1. frame read as RGB (PIL, as ``load_bin_image``); background read with cv2 then BGR->RGB
     (as ``get_bg_img``)
  2. diff = uint8(clip((int32(img) - int32(bg)) / 255 + 0.5, 0, 1) * 255)   (``compute_diff``)
  3. if h < w: rotate 90 deg clockwise (``cv2.ROTATE_90_CLOCKWISE``)
  4. if h / w != 4 / 3: center crop to h2 = int(h / (4/3)) rows (w unchanged)
  5. PIL RGB -> ``transforms.Resize((224, 224), antialias=True)`` -> ``ToTensor`` ([0, 1] float32)

Two frames are processed independently and concatenated along channels:
``[diff(frame_k), diff(frame_{k-2})]`` -> tensor [6, 224, 224]
(same order as sparsh ``VisionTactileForceFieldDataset._get_tactile_images``: ref frame first).

This module does NOT import sparsh; tests/test_preprocess.py checks pixel equality against it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMG_SIZE = (224, 224)
DIFF_OFFSET = 0.5
ASPECT = 4 / 3

_RESIZE_TO_TENSOR = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE[0], IMG_SIZE[1]), antialias=True),
        transforms.ToTensor(),
    ]
)


def read_frame_rgb(path: str | Path) -> np.ndarray:
    """Read a tactile frame as HxWx3 uint8 RGB (PIL decode, like sparsh ``load_bin_image``)."""
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"frame must have 3 channels, got shape {arr.shape}: {path}")
    return arr


def read_background_rgb(path: str | Path) -> np.ndarray:
    """Read a background image as HxWx3 uint8 RGB (cv2 + BGR->RGB, like sparsh ``get_bg_img``)."""
    bg = cv2.imread(str(path))
    if bg is None:
        raise FileNotFoundError(f"cannot read background: {path}")
    return cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)


def compute_diff(img: np.ndarray, bg: np.ndarray, offset: float = DIFF_OFFSET) -> np.ndarray:
    """uint8(clip((img - bg) / 255 + offset, 0, 1) * 255), identical arithmetic to sparsh."""
    if img.shape != bg.shape:
        raise ValueError(f"frame/background shape mismatch: {img.shape} vs {bg.shape}")
    d = np.int32(img) - np.int32(bg)
    d = d / 255.0 + offset
    d = np.clip(d, 0.0, 1.0)
    return np.uint8(d * 255.0)


def rotate_crop(img: np.ndarray) -> np.ndarray:
    """Landscape -> rotate 90 deg clockwise; then center-crop rows to aspect h/w = 4/3."""
    h, w = img.shape[:2]
    if h < w:
        img = np.ascontiguousarray(np.rot90(img, k=-1))
    h, w = img.shape[:2]
    if h / w != ASPECT:
        h2, w2 = int(h / ASPECT), w
        img = img[int((h - h2) / 2) : int((h + h2) / 2), int((w - w2) / 2) : int((w + w2) / 2)]
    return img


def diff_image(frame: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Background-subtracted, rotated, cropped uint8 RGB image (== load_sample_from_buf pixels)."""
    return rotate_crop(compute_diff(frame, bg, offset=DIFF_OFFSET))


def to_model_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float32 [3, 224, 224] in [0, 1] (PIL Resize antialias + ToTensor)."""
    return _RESIZE_TO_TENSOR(Image.fromarray(img_uint8).convert("RGB"))


def frame_tensor(frame_path: str | Path, bg: np.ndarray) -> torch.Tensor:
    return to_model_tensor(diff_image(read_frame_rgb(frame_path), bg))


def make_input(
    frame_path_k: str | Path,
    frame_path_km2: str | Path,
    bg_path: str | Path,
    bg: np.ndarray | None = None,
) -> torch.Tensor:
    """IN-main 6-channel input [diff(frame_k), diff(frame_{k-2})], float32 [6, 224, 224]."""
    if bg is None:
        bg = read_background_rgb(bg_path)
    return torch.cat([frame_tensor(frame_path_k, bg), frame_tensor(frame_path_km2, bg)], dim=0)
