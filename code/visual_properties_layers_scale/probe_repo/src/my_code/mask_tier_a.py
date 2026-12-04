# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Segment the foreground by flood-filling border-connected background pixels."""

from __future__ import annotations

import numpy as np

from .bg_detect import BackgroundInfo
from .config import TierAFloodfillConfig


def mask_from_threshold_floodfill(
    image: np.ndarray,                        # [H, W, 3] uint8, RGB
    bg_info: BackgroundInfo,
    tolerance: float | None = None,           # None 时按 border_std 自适应计算
    cfg: TierAFloodfillConfig | None = None,
) -> np.ndarray:                              # 返回 [H, W] float32, {0.0, 1.0}
    """Flood the background from the corners and edge centers using a border-adaptive RGB tolerance."""
    import cv2

    if cfg is None:
        cfg = TierAFloodfillConfig()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"mask_from_threshold_floodfill 需要 [H,W,3] RGB 图，收到 shape={image.shape}")

    h, w = image.shape[:2]

    if tolerance is None:
        tolerance = max(cfg.base_tolerance, cfg.adaptive_k * float(bg_info.border_std))
    tol = (int(round(tolerance)),) * 3  # 每通道相同容差

    # floodFill 需要比原图大 2 像素的 mask（uint8, 初始全 0）
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = image.copy()  # FLOODFILL_MASK_ONLY 下不会改 work，但仍传一份副本更安全

    # 种子：四角 + 四边中点（避免物体正好压住某一个角）
    seeds = [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2),
    ]
    # 只更新 mask、把连通背景标为 255、8 连通。
    # FLOODFILL_FIXED_RANGE：候选像素与"种子(背景色)"比较，只填接近背景色的像素；
    # 若不加它（默认 floating-range，比较相邻像素差），会沿抗锯齿渐变边缘"爬"进
    flags = 8 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    for sx, sy in seeds:
        # 已被标记过的种子跳过，避免重复填充
        if flood_mask[sy + 1, sx + 1] != 0:
            continue
        cv2.floodFill(work, flood_mask, (int(sx), int(sy)), 0, tol, tol, flags)

    # flood_mask 中被标 255 的是"与边框连通的背景"；去掉外圈 padding
    bg = flood_mask[1 : h + 1, 1 : w + 1] > 0
    foreground = np.logical_not(bg).astype(np.float32)
    return foreground
