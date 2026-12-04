# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Read ABO image indexes and listing shards. Image paths come from the index path column."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

from .config import PathsConfig


# ---------------------------------------------------------------------------
# 图片索引
# ---------------------------------------------------------------------------
def load_images_index(images_csv_gz: str | Path):
    """Index the official image ID, dimensions, and relative image path."""
    import pandas as pd

    df = pd.read_csv(images_csv_gz, compression="gzip", dtype={"image_id": str, "path": str})
    df = df.set_index("image_id", drop=False)
    return df


def image_abs_path(paths: PathsConfig, rel_path: str) -> Path:
    """images.csv 的 path 列 -> 绝对路径。"""
    return paths.images_dir() / rel_path


def mask_rel_path(rel_path: str) -> str:
    """Mirror the input image path in the mask directory using a PNG suffix."""
    p = Path(rel_path)
    return str(p.with_suffix(".png"))


def mask_abs_path(paths: PathsConfig, rel_path: str, tier: str | None = None) -> Path:
    """mask 输出绝对路径；tier=None 表示 final/ 目录（附录 A）。"""
    return paths.masks_dir(tier) / mask_rel_path(rel_path)


# ---------------------------------------------------------------------------
# 图片读写
# ---------------------------------------------------------------------------
def read_image_rgb(path: str | Path):
    """读图为 [H, W, 3] uint8 RGB；失败返回 None（供上层归入 corrupt_images）。"""
    import cv2
    import numpy as np

    try:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            return None
        return np.ascontiguousarray(rgb)
    except Exception:
        return None


def save_mask_png(mask, path: str | Path) -> None:
    """Save a floating-point mask in [0, 1] as a grayscale PNG."""
    import cv2
    import numpy as np

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    cv2.imwrite(str(out), arr)


def load_mask_png(path: str | Path):
    """读回 mask PNG 为 [0,1] float32；失败返回 None。"""
    import cv2
    import numpy as np

    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        return None
    return arr.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# listings 迭代
# ---------------------------------------------------------------------------
def iter_listings(listings_dir: str | Path) -> Iterator[dict]:
    """遍历 listings_{0..f}.json.gz 的每一条记录（JSON Lines），逐条 yield dict。"""
    d = Path(listings_dir)
    shards = sorted(d.glob("listings_*.json.gz"))
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def get_field_value(record: dict, key: str, lang_prefix: str = "en"):
    """Read a localized ABO listing value, preferring the requested language."""
    entries = record.get(key)
    if not entries:
        return None
    if isinstance(entries, str):
        return entries
    en = [e for e in entries if isinstance(e, dict) and str(e.get("language_tag", "")).lower().startswith(lang_prefix)]
    pick = en[0] if en else (entries[0] if isinstance(entries[0], dict) else None)
    return pick.get("value") if pick else None


def get_main_image_id(record: dict) -> str | None:
    """Read the main catalog image ID."""
    v = record.get("main_image_id")
    if isinstance(v, list) and v:
        v = v[0]
    return str(v) if v else None


def get_other_image_ids(record: dict) -> list[str]:
    """Read the listing's additional catalog image IDs."""
    v = record.get("other_image_id")
    if not v:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


def get_item_id(record: dict) -> str | None:
    v = record.get("item_id")
    return str(v) if v else None
