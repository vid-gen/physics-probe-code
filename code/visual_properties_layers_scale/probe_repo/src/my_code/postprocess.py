# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Remove small components, fill holes, and smooth the foreground mask."""

from __future__ import annotations

import numpy as np


def postprocess_mask(
    raw_mask: np.ndarray,                       # [H, W] float32, [0, 1]
    min_component_area_ratio: float = 0.001,
    keep_largest_k: int = 1,
    morphology_kernel: int = 3,
    morphology_iterations: int = 1,
    fill_holes: bool = True,
) -> np.ndarray:                                # 返回 [H, W] float32, [0, 1]
    """Filter components, fill holes, and apply morphology. Use keep_largest_k=0 to retain every qualifying component."""
    import cv2
    from scipy import ndimage

    if raw_mask.ndim != 2:
        raise ValueError(f"postprocess_mask 需要 [H, W] mask，收到 shape={raw_mask.shape}")

    raw = np.clip(raw_mask.astype(np.float32), 0.0, 1.0)
    h, w = raw.shape
    total_px = float(h * w)

    # 1. 二值化（阈值 0.5）用于连通域/形状分析；返回值仍保留 raw 软值
    binary = (raw >= 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return np.zeros_like(raw)

    # 2. 连通域分析，丢弃面积占比过小的碎块（JPEG 噪点、孤立文字碎片）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep_mask = np.zeros((h, w), dtype=np.uint8)
    comp_areas = []  # (label, area)，不含背景 label 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area / total_px >= min_component_area_ratio:
            comp_areas.append((lbl, area))

    if not comp_areas:
        return np.zeros_like(raw)

    # 3. 按面积降序保留前 keep_largest_k 个（<=0 表示全部保留）
    comp_areas.sort(key=lambda x: x[1], reverse=True)
    kept = comp_areas if keep_largest_k is None or keep_largest_k <= 0 else comp_areas[:keep_largest_k]
    for lbl, _ in kept:
        keep_mask[labels == lbl] = 1

    # 4. 填洞（处理反光/镂空造成的假洞）
    if fill_holes:
        keep_mask = ndimage.binary_fill_holes(keep_mask).astype(np.uint8)

    # 5. 形态学开->闭，椭圆核，去毛刺 + 平滑 + 连接细缝
    if morphology_kernel and morphology_kernel >= 1 and morphology_iterations >= 1:
        k = int(morphology_kernel)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        keep_mask = cv2.morphologyEx(keep_mask, cv2.MORPH_OPEN, elem, iterations=morphology_iterations)
        keep_mask = cv2.morphologyEx(keep_mask, cv2.MORPH_CLOSE, elem, iterations=morphology_iterations)

    # 6. 用二值 keep-mask 裁剪原始软 mask（保留 rembg/SAM 的软边缘）
    output = raw * keep_mask.astype(np.float32)
    return output
