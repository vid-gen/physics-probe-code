# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Estimate background color and uniformity from the image border."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .config import BackgroundDetectionConfig


class BackgroundInfo(NamedTuple):
    """Color and uniformity estimates for the border of an RGB image."""

    is_white_bg: bool          # 是否判定为白底/纯色底
    bg_color_rgb: tuple        # 边框区域的代表色 (r, g, b)，0-255
    border_std: float          # 边框区域像素的标准差（衡量"纯净"程度）
    confidence: float          # 0-1，越高越确定是白底


def _sample_border_pixels(image: np.ndarray, border_width: int) -> np.ndarray:
    """取最外圈 border_width 像素的环形区域，返回 [N, 3] 的像素数组。"""
    h, w = image.shape[:2]
    bw = int(max(1, min(border_width, h // 2, w // 2)))
    top = image[:bw, :, :].reshape(-1, 3)
    bottom = image[h - bw :, :, :].reshape(-1, 3)
    left = image[bw : h - bw, :bw, :].reshape(-1, 3)
    right = image[bw : h - bw, w - bw :, :].reshape(-1, 3)
    return np.concatenate([top, bottom, left, right], axis=0)


def detect_white_background(
    image: np.ndarray,                                 # [H, W, 3] uint8, RGB
    cfg: BackgroundDetectionConfig | None = None,
    border_width: int | None = None,
) -> BackgroundInfo:
    """Estimate the catalog background from a border ring in Lab space."""
    import cv2  # 延迟 import：只有真正调用时才需要 opencv

    if cfg is None:
        cfg = BackgroundDetectionConfig()
    bw = cfg.border_width_px if border_width is None else border_width

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"detect_white_background 需要 [H,W,3] RGB 图，收到 shape={image.shape}")

    border_rgb = _sample_border_pixels(image, bw)  # [N, 3] uint8, RGB
    bg_color_rgb = tuple(int(v) for v in np.median(border_rgb, axis=0))

    # RGB -> Lab（OpenCV 的 8-bit Lab：L∈[0,255], a,b∈[0,255] 且中性≈128）
    border_lab = cv2.cvtColor(border_rgb.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)
    border_lab = border_lab.reshape(-1, 3).astype(np.float32)
    L, a, b = border_lab[:, 0], border_lab[:, 1], border_lab[:, 2]

    L_median = float(np.median(L))
    chroma_median = float(np.median(np.hypot(a - 128.0, b - 128.0)))  # 偏离中性灰的色度
    border_std = float(border_rgb.astype(np.float32).std())

    cond_bright = L_median >= cfg.white_L_min
    cond_neutral = chroma_median <= cfg.white_chroma_max
    cond_clean = border_std <= cfg.white_std_max
    is_white_bg = bool(cond_bright and cond_neutral and cond_clean)

    # confidence：三项软距离的乘积（各项 0-1，越满足越接近 1）
    conf_bright = _soft_ge(L_median, cfg.white_L_min, span=20.0)
    conf_neutral = _soft_le(chroma_median, cfg.white_chroma_max, span=6.0)
    conf_clean = _soft_le(border_std, cfg.white_std_max, span=10.0)
    confidence = float(conf_bright * conf_neutral * conf_clean)

    return BackgroundInfo(
        is_white_bg=is_white_bg,
        bg_color_rgb=bg_color_rgb,
        border_std=border_std,
        confidence=confidence,
    )


def _soft_ge(value: float, threshold: float, span: float) -> float:
    """value 越超过 threshold 越接近 1；低于 threshold-span 时为 0。"""
    return float(np.clip((value - (threshold - span)) / span, 0.0, 1.0))


def _soft_le(value: float, threshold: float, span: float) -> float:
    """value 越低于 threshold 越接近 1；高于 threshold+span 时为 0。"""
    return float(np.clip(((threshold + span) - value) / span, 0.0, 1.0))
