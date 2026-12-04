# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Parse listing weights and map material descriptions to coarse material classes."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

# 7.2 节：mass 单位 -> kg 换算表（标准物理常数，含常见别名）。
UNIT_TO_KG: dict[str, float] = {
    "kilograms": 1.0, "kilogram": 1.0, "kg": 1.0,
    "grams": 0.001, "gram": 0.001, "g": 0.001,
    "milligrams": 1e-6, "milligram": 1e-6, "mg": 1e-6,
    "pounds": 0.45359237, "pound": 0.45359237, "lb": 0.45359237, "lbs": 0.45359237,
    "ounces": 0.028349523125, "ounce": 0.028349523125, "oz": 0.028349523125,
}

# dict 顺序 = 主 label 优先级（靠前优先）；synthetic 放最后作兜底，避免
# "synthetic leather" 被判成 synthetic（先命中 leather）。
# 匹配用词边界（见 _match_categories），故短词如 "pu"/"silicon" 不会误匹配
# ("spun" 不含 \bpu\b；"silicone" 不含 \bsilicon\b，两拼写各列一词)。
MATERIAL_KEYWORD_MAP: dict[str, list[str]] = {
    "wood": ["wood", "wooden", "oak", "pine", "walnut", "bamboo", "mdf", "plywood", "rattan", "wicker"],
    "metal": ["metal", "stainless steel", "steel", "iron", "aluminum", "aluminium", "brass", "copper", "chrome"],
    "glass": ["tempered glass", "glass", "crystal"],
    "ceramic_stone": ["ceramic", "porcelain", "stone", "marble", "granite", "concrete", "clay"],
    # leather：并入 PU/聚氨酯（鞋包里 PU=人造革，视觉近皮革）
    "leather": ["faux leather", "pu leather", "leather", "suede", "polyurethane", "pu"],
    # fabric：并入 mesh/nylon（鞋类高频网面/尼龙）
    "fabric_textile": ["fabric", "textile", "cotton", "linen", "polyester", "velvet",
                        "upholstery", "canvas", "wool", "mesh", "nylon"],
    "plastic": ["plastic", "acrylic", "pvc", "polypropylene", "abs", "polycarbonate", "resin"],
    "rubber_foam": ["rubber", "silicone", "silicon", "foam"],
    "paper": ["paper", "cardboard"],
    # synthetic：最高频(1174)且视觉模糊，独立成类；放最后 = 最低优先级兜底
    "synthetic": ["synthetic"],
}

TRANSPARENT_MATERIAL_KEYWORDS = ["glass", "acrylic", "crystal", "tempered glass"]


# ---------------------------------------------------------------------------
# mass
# ---------------------------------------------------------------------------
@dataclass
class MassResult:
    mass_kg: float | None
    source_unit: str | None
    has_mass: bool
    is_ambiguous: bool = False   # item_weight 多元素且数值不一致
    is_outlier: bool = False     # 落在合理性范围之外（需传入 sanity_range 才判定）
    warnings: list[str] = field(default_factory=list)


def _extract_weight_entries(listing_record: dict) -> list[dict]:
    """Read the item_weight entries from the listing."""
    entries = listing_record.get("item_weight")
    if entries is None:
        return []
    if isinstance(entries, dict):  # 兜底：个别记录可能不是 list
        return [entries]
    return list(entries)


def _entry_to_kg(entry: dict) -> tuple[float | None, str | None]:
    """Convert an item-weight entry to kilograms, preferring its original value and unit."""
    unit = entry.get("unit")
    value = entry.get("value")
    if unit is None or value is None:
        # 回退尝试 normalized_value（若原始字段缺失）
        nv = entry.get("normalized_value") or {}
        unit = nv.get("unit", unit)
        value = nv.get("value", value)
    if unit is None or value is None:
        return None, None
    unit_norm = str(unit).lower().strip()
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None, unit_norm
    factor = UNIT_TO_KG.get(unit_norm)
    if factor is None:
        return None, unit_norm  # 未识别单位，不做猜测性换算（7.2 步骤 3）
    return value_f * factor, unit_norm


def parse_mass(
    listing_record: dict,
    sanity_range_kg: tuple[float, float] | None = (0.001, 2000.0),
) -> MassResult:
    """富信息版 mass 解析（供 manifest 使用），实现 7.2 节全部规则。"""
    entries = _extract_weight_entries(listing_record)
    if not entries:
        return MassResult(None, None, has_mass=False)

    parsed = [_entry_to_kg(e) for e in entries]
    valid = [(kg, u) for kg, u in parsed if kg is not None]
    if not valid:
        # 有 item_weight 但单位无法识别：记录原始单位供上层写 unrecognized_units.csv
        unit = parsed[0][1] if parsed else None
        return MassResult(None, unit, has_mass=False, warnings=["unrecognized_unit"])

    warnings: list[str] = []
    is_ambiguous = False
    # 多元素：数值一致取一；不一致取第一 + 标 ambiguous（7.2 步骤 1）
    kgs = [kg for kg, _ in valid]
    if len(kgs) > 1 and (max(kgs) - min(kgs)) > 1e-6 * max(kgs):
        is_ambiguous = True
        warnings.append("multi_weight_entries_disagree")
    mass_kg, source_unit = valid[0]

    is_outlier = False
    if sanity_range_kg is not None:
        lo, hi = sanity_range_kg
        if not (lo <= mass_kg <= hi):
            is_outlier = True
            warnings.append("mass_outlier")

    return MassResult(
        mass_kg=mass_kg,
        source_unit=source_unit,
        has_mass=True,
        is_ambiguous=is_ambiguous,
        is_outlier=is_outlier,
        warnings=warnings,
    )


def parse_item_weight(listing_record: dict) -> tuple[float | None, str | None]:
    """Return the weight in kilograms and its original unit."""
    r = parse_mass(listing_record, sanity_range_kg=None)
    return r.mass_kg, r.source_unit


# ---------------------------------------------------------------------------
# material
# ---------------------------------------------------------------------------
@dataclass
class MaterialResult:
    material_raw_list: list[str]
    material_label: str | None
    has_material: bool
    is_multi: bool = False
    lang_not_en: bool = False
    hint_transparent: bool = False


_PUNCT_RE = re.compile(r"[^\w\s]+")


def _extract_material_entries(listing_record: dict) -> list[dict]:
    entries = listing_record.get("material")
    if entries is None:
        return []
    if isinstance(entries, dict):
        return [entries]
    return list(entries)


def _match_categories(text: str) -> set[str]:
    """在规范化文本里做关键词【词边界】匹配，返回命中的粗类目集合。

    词边界(\\b...\\b)避免短词误匹配（"pu" 不会命中 "spun"；"silicon" 不命中
    "silicone"），多词短语（"stainless steel"）同样按整体匹配。
    """
    hits: set[str] = set()
    for category, keywords in MATERIAL_KEYWORD_MAP.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", text):
                hits.add(category)
                break
    return hits


def parse_material_full(listing_record: dict) -> MaterialResult:
    """富信息版 material 解析（供 manifest 使用），实现 7.3 节全部规则。"""
    entries = _extract_material_entries(listing_record)
    if not entries:
        return MaterialResult([], None, has_material=False)

    # 1. 优先英文条目
    en_entries = [e for e in entries if str(e.get("language_tag", "")).lower().startswith("en")]
    lang_not_en = False
    use_entries = en_entries
    if not en_entries:
        lang_not_en = True
        use_entries = entries  # 保留原始，但标记 lang_not_en

    raw_list = [str(e.get("value", "")).strip() for e in use_entries if e.get("value")]
    if not raw_list:
        return MaterialResult([], None, has_material=False, lang_not_en=lang_not_en)

    # 2-3. 文本规范化 + 关键词匹配
    joined = " , ".join(raw_list).lower()
    joined_norm = _PUNCT_RE.sub(" ", joined)
    hint_transparent = any(k in joined_norm for k in TRANSPARENT_MATERIAL_KEYWORDS)
    categories = _match_categories(joined_norm)

    # 4. 归一化标签：主 label 按 MATERIAL_KEYWORD_MAP 定义序（synthetic 最后）
    #    取优先级最高的单一类目；命中多类仍标 is_multi（审计用）。
    if not categories:
        return MaterialResult(raw_list, None, has_material=False,
                              lang_not_en=lang_not_en, hint_transparent=hint_transparent)
    primary = next((c for c in MATERIAL_KEYWORD_MAP if c in categories), None)
    return MaterialResult(raw_list, primary, has_material=True,
                          is_multi=(len(categories) > 1),
                          lang_not_en=lang_not_en, hint_transparent=hint_transparent)


def parse_material(listing_record: dict) -> tuple[list[str], str | None]:
    """Return the raw material strings and the mapped material class."""
    r = parse_material_full(listing_record)
    return r.material_raw_list, r.material_label
