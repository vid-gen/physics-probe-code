# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""ABO mass sampling, weight conversion, and segmentation prompts."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict

from . import io_utils
from .config import PathsConfig
from .prompt_map import get_prompt

LB_TO_G = 453.59237

# 对 get_prompt 规则回退会出问题的 ABO product_type（拼接词/太泛）补充自然语言 prompt。
PROMPT_SUPPLEMENT: dict[str, str] = {
    "FINENECKLACEBRACELETANKLET": "necklace",
    "FASHIONNECKLACEBRACELETANKLET": "necklace",
    "FINEEARRING": "earring",
    "FASHIONEARRING": "earring",
    "FINERING": "ring",
    "FINEOTHER": "jewelry",
    "FASHIONOTHER": "jewelry",
    "FINENECKLACE": "necklace",
    "HOME_BED_AND_BATH": "bedding",
    "HOME_FURNITURE_AND_DECOR": "furniture",
    "HOME": "home decor object",
    "HEALTH_PERSONAL_CARE": "personal care product",
    "OFFICE_PRODUCTS": "office supply",
    "PET_SUPPLIES": "pet product",
    "SPORTING_GOODS": "sports equipment",
    "JANITORIAL_SUPPLY": "cleaning bottle",
    "FOOD_SERVICE_SUPPLY": "food container",
    "DRINKING_CUP": "cup",
    "LIGHT_FIXTURE": "light fixture",
    "STOOL_SEATING": "stool",
    "SEATING": "seat",
    "BABY_PRODUCT": "baby product",
    "ELECTRONIC_CABLE": "cable",
    "ACCESSORY": "accessory",
    "SHAPEWEAR": "garment",
}


def build_prompt(product_type: str) -> str:
    if product_type in PROMPT_SUPPLEMENT:
        return PROMPT_SUPPLEMENT[product_type]
    p = get_prompt(product_type)
    if p.startswith("abis "):   # Amazon 内部前缀，无语义
        p = p[5:]
    return p


def clean_grams(record: dict) -> float | None:
    """item_weight -> 克（仅取 normalized_value，单位恒为 pounds）。
    clean 定义：1g ≤ g ≤ 50000g 且 |g-50|≥0.6（排除 50g 默认占位与 0/越界错误）。
    与"136 品类"计数口径一致。"""
    w = record.get("item_weight")
    if not w:
        return None
    for entry in w:
        nv = entry.get("normalized_value")
        if nv and nv.get("value") is not None:
            unit = str(nv.get("unit", "")).lower()
            val = float(nv["value"])
            g = val * LB_TO_G if unit in ("pounds", "pound", "lb", "lbs") else (
                val if unit in ("grams", "gram", "g") else
                val * 1000.0 if unit in ("kilograms", "kilogram", "kg") else
                val * 28.349523125 if unit in ("ounces", "ounce", "oz") else
                val * 0.001 if unit in ("milligrams", "milligram", "mg") else None)
            if g is None:
                return None
            if 1.0 <= g <= 50000.0 and abs(g - 50.0) >= 0.6:
                return g
            return None
    return None


def collect_candidates(paths: PathsConfig):
    """扫 listings 一遍：按 product_type 收集 (item_id, image_id, rel_path, grams)。
    仅保留有 clean 质量且 main_image 在 images 索引中的记录。"""
    idx = io_utils.load_images_index(paths.images_csv())
    id2path = dict(zip(idx["image_id"], idx["path"]))
    cand: dict[str, list[tuple]] = defaultdict(list)
    n_seen = 0
    for rec in io_utils.iter_listings(paths.listings_dir()):
        n_seen += 1
        pt = io_utils.get_field_value(rec, "product_type")
        if not pt:
            continue
        g = clean_grams(rec)
        if g is None:
            continue
        iid = io_utils.get_main_image_id(rec)
        if not iid or iid not in id2path:
            continue
        item_id = io_utils.get_item_id(rec) or ""
        cand[pt].append((item_id, iid, id2path[iid], round(g, 3)))
    return cand, n_seen


def select(cand: dict, n_per_cat: int, min_per_cat: int, seed: int):
    """候选数 ≥min_per_cat 的品类，每类确定性随机抽 n_per_cat 个（不足则取全部）。"""
    chosen: dict[str, list[tuple]] = {}
    for pt, rows in cand.items():
        if len(rows) < min_per_cat:
            continue
        uniq = sorted(set(rows), key=lambda r: (r[0], r[1]))  # 按 item_id,image_id 定序
        s = int(hashlib.sha256(f"{seed}:{pt}".encode()).hexdigest()[:8], 16)
        rng = random.Random(s)
        chosen[pt] = uniq if len(uniq) <= n_per_cat else rng.sample(uniq, n_per_cat)
    return dict(sorted(chosen.items()))
