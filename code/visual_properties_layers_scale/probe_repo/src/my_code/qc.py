# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Measure foreground area, connected components, solidity, and border contact."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import QCConfig


@dataclass
class QCMetrics:
    """Mask measurements and quality flags."""

    foreground_ratio: float         # mask.mean()
    num_components: int             # 二值化后的连通域个数（不含背景）
    largest_component_ratio: float  # 最大连通域面积 / 总前景面积
    second_largest_ratio: float     # 次大连通域面积 / 总前景面积（多物体信号）
    solidity: float                 # 最大连通域面积 / 其凸包面积
    border_touch_ratio: float       # mask 触碰图像边框的像素占边框总长度比例
    soft_score: float               # 0-1 加权综合分（见 4.2 节）
    pass_flag: bool                 # 是否通过 QC
    fail_reasons: list[str] = field(default_factory=list)  # 未通过时的具体原因
    is_multi_object: bool = False   # second_largest_ratio 超阈值 -> 疑似多物体


def compute_mask_qc(
    mask: np.ndarray,                  # [H, W] float32, [0, 1]（可软可硬）
    image: np.ndarray | None = None,   # 预留接口，供未来基于图像内容的质控
    cfg: QCConfig | None = None,
) -> QCMetrics:
    """Compute mask area, connected components, solidity, and border contact."""
    import cv2

    if cfg is None:
        cfg = QCConfig()
    if mask.ndim != 2:
        raise ValueError(f"compute_mask_qc 需要 [H, W] mask，收到 shape={mask.shape}")

    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    foreground_ratio = float(m.mean())

    binary = (m >= 0.5).astype(np.uint8)
    fg_px = int(binary.sum())

    # ---- 连通域相关指标 ----
    num_components = 0
    largest_component_ratio = 0.0
    second_largest_ratio = 0.0
    solidity = 0.0
    if fg_px > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        areas = sorted((int(stats[l, cv2.CC_STAT_AREA]) for l in range(1, num_labels)), reverse=True)
        num_components = len(areas)
        total_fg = float(sum(areas)) if areas else 1.0
        if areas:
            largest_component_ratio = areas[0] / total_fg
            if len(areas) >= 2:
                second_largest_ratio = areas[1] / total_fg
            # solidity = 最大连通域面积 / 其凸包面积
            largest_label = 1 + int(np.argmax([stats[l, cv2.CC_STAT_AREA] for l in range(1, num_labels)]))
            solidity = _largest_component_solidity(labels, largest_label)

    # ---- 边框接触比例（落在最外 2px 带内的前景 / 边框带总像素）----
    border_touch_ratio = _border_touch_ratio(binary, band=2)

    # ---- 多物体判定（依据 3.2.4 字段定义：次大/总前景 > 阈值）----
    is_multi_object = second_largest_ratio > cfg.second_largest_ratio_multi_object_thresh

    fail_reasons: list[str] = []
    if foreground_ratio < cfg.fg_ratio_min:
        fail_reasons.append("fg_ratio_too_low")
    if foreground_ratio > cfg.fg_ratio_max:
        fail_reasons.append("fg_ratio_too_high")
    hard_fail = len(fail_reasons) > 0

    soft_score = (
        cfg.weight_largest_component_ratio * largest_component_ratio
        + cfg.weight_solidity * float(np.clip(solidity, 0.0, 1.0))
        + cfg.weight_border_touch * (1.0 - border_touch_ratio)
    )
    if soft_score < cfg.qc_soft_pass_threshold:
        fail_reasons.append("low_soft_score")
    # 记录低分子项，便于统计"哪类问题最常见"（4.2 节）
    if float(np.clip(solidity, 0.0, 1.0)) < 0.5:
        fail_reasons.append("low_solidity")
    if border_touch_ratio > 0.5:
        fail_reasons.append("high_border_touch")

    pass_flag = (not hard_fail) and (soft_score >= cfg.qc_soft_pass_threshold)

    return QCMetrics(
        foreground_ratio=foreground_ratio,
        num_components=num_components,
        largest_component_ratio=largest_component_ratio,
        second_largest_ratio=second_largest_ratio,
        solidity=solidity,
        border_touch_ratio=border_touch_ratio,
        soft_score=float(soft_score),
        pass_flag=bool(pass_flag),
        fail_reasons=fail_reasons,
        is_multi_object=bool(is_multi_object),
    )


def _largest_component_solidity(labels: np.ndarray, largest_label: int) -> float:
    """最大连通域的 solidity = 面积 / 凸包面积。"""
    import cv2

    comp = (labels == largest_label).astype(np.uint8)
    area = float(comp.sum())
    if area <= 0:
        return 0.0
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0:
        return 0.0
    return float(np.clip(area / hull_area, 0.0, 1.0))


def _border_touch_ratio(binary: np.ndarray, band: int = 2) -> float:
    """Return the fraction of the edge band occupied by foreground."""
    h, w = binary.shape
    b = int(max(1, min(band, h // 2, w // 2)))
    border_zone = np.zeros_like(binary, dtype=bool)
    border_zone[:b, :] = True
    border_zone[h - b :, :] = True
    border_zone[:, :b] = True
    border_zone[:, w - b :] = True
    band_total = int(border_zone.sum())
    if band_total == 0:
        return 0.0
    touch = int(np.logical_and(binary > 0, border_zone).sum())
    return float(touch / band_total)
