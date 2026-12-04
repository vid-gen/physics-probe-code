# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Configuration for ABO image indexing and foreground masks."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BackgroundDetectionConfig:
    """Thresholds for classifying the image border."""

    border_width_px: int = 8      # 采样边框环宽度
    white_L_min: float = 235.0    # Lab 空间 L 通道中位数阈值（0-255 scale）
    white_chroma_max: float = 6.0  # |a|,|b| 偏离中性色的最大中位数
    white_std_max: float = 10.0   # 边框像素标准差上限


@dataclass
class TierAFloodfillConfig:
    """Color tolerance for the border-connected flood fill."""

    base_tolerance: float = 12.0  # loDiff/upDiff 基础容差（每通道，0-255 scale）
    adaptive_k: float = 3.0       # tol = max(base_tolerance, adaptive_k * border_std)


@dataclass
class PostprocessConfig:
    """Connected-component and morphology settings."""

    min_component_area_ratio: float = 0.001  # 丢弃面积占比小于此值的连通域
    keep_largest_k: int = 1                  # 多物体图时置为不生效，见 6.1 节
    morphology_kernel: int = 3               # 椭圆结构元边长（像素）
    morphology_iterations: int = 1
    fill_holes: bool = True


@dataclass
class QCConfig:
    """Thresholds and weights for foreground mask statistics."""

    fg_ratio_min: float = 0.02   # 前景占比硬性下限
    fg_ratio_max: float = 0.90   # 前景占比硬性上限
    second_largest_ratio_multi_object_thresh: float = 0.30  # 超过则标 is_multi_object
    weight_largest_component_ratio: float = 0.3  # soft_score 加权项 (W_LARGEST)
    weight_solidity: float = 0.3                 # soft_score 加权项 (W_SOLIDITY)
    weight_border_touch: float = 0.4             # soft_score 加权项 (W_BORDER)
    qc_soft_pass_threshold: float = 0.6


@dataclass
class PathsConfig:
    """Locations of the official ABO inputs and locally derived files."""

    abo_root: str = field(default_factory=lambda: os.getenv("ABO_ROOT", "data/ABO"))
    derived_root: str = field(default_factory=lambda: os.getenv("ABO_DERIVED_ROOT", "data/ABO_derived"))
    mask_version: str = "v1"            # 缓存版本前缀，见 8.4 节（升级不覆盖旧结果）

    # ---- 下面是由上面派生的常用子路径（只读辅助，不参与 yaml 序列化） ----
    def images_dir(self) -> Path:
        return Path(self.abo_root) / "images" / "small"

    def images_csv(self) -> Path:
        return Path(self.abo_root) / "images" / "metadata" / "images.csv.gz"

    def listings_dir(self) -> Path:
        return Path(self.abo_root) / "listings" / "metadata"

    def masks_dir(self, tier: str | None = None) -> Path:
        """Return the cache directory for a mask extraction stage."""
        root = Path(self.derived_root) / "masks"
        sub = {
            "A": f"{self.mask_version}_white_threshold",
            "B": f"{self.mask_version}_rembg",
            "C": f"{self.mask_version}_sam",
            None: "final",
        }[tier]
        return root / sub

    def qc_parquet(self) -> Path:
        return Path(self.derived_root) / "qc" / "mask_qc.parquet"

    def labels_dir(self) -> Path:
        return Path(self.derived_root) / "labels"

    def manifest_dir(self) -> Path:
        return Path(self.derived_root) / "manifest"

    def corrupt_images_csv(self) -> Path:
        return Path(self.derived_root) / "corrupt_images.csv"

    def logs_dir(self) -> Path:
        return Path(self.derived_root) / "logs"
