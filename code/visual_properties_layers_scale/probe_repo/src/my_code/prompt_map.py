# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Map ABO catalog product types to SAM3 text prompts."""

from __future__ import annotations

PROMPT_MAP: dict[str, str] = {
    "CELLULAR_PHONE_CASE": "phone case",
    "SHOES": "shoe",
    "BOOT": "boot",
    "SANDAL": "sandal",
    "HANDBAG": "handbag",
    "SUITCASE": "suitcase",
    "CHAIR": "chair",
    "SOFA": "sofa",
    "TABLE": "table",
    "HAT": "hat",
    "LAMP": "lamp",
    "RUG": "rug",
    "GROCERY": "food package",
    "HARDWARE_HANDLE": "handle",
    "WALL_ART": "framed picture",
    "FLAT_SHEET": "bed sheet",
    "NECKLACE": "necklace",
    "EARRING": "earring",
    "HANDBAG_ACCESSORY": "bag",
}

# 需要去掉的品类前缀噪声（规则回退用）
_STRIP_PREFIXES = ("home ", "fine ", "cellular ")


def get_prompt(product_type: str, item_name: str | None = None) -> str:
    """Return the mapped category name, falling back to normalized words from product_type."""
    if product_type in PROMPT_MAP:
        return PROMPT_MAP[product_type]
    s = product_type.lower().replace("_", " ").strip()
    for pre in _STRIP_PREFIXES:
        if s.startswith(pre):
            s = s[len(pre):].strip()
    return s or product_type.lower()
