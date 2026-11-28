"""PACO-LVIS material-pair instance construction (plan M2 steps a-d).

PACO-LVIS (Ramanathan et al., CVPR 2023) annotates COCO photos with **object**
and **part** masks plus attributes (color / pattern_marking / material /
transparency).  For the material-pair probe this module

a. reads the three PACO json splits and inventories the material attribute
   vocabulary (14 values, attribute ids 41-54) and per-material instance counts;
b. keeps instances with **exactly one** material value (multi-label dropped),
   records object vs part (via ``obj_ann_id``) and the parent object, and maps
   the raw material to one of the common-8 classes (unmappable -> ``None``);
c. decodes each segmentation (COCO **polygon** for objects, compressed **RLE**
   for parts) to a binary mask and keeps it iff the mask has ``>= 1024`` native
   pixels **and** ``>= 4`` object patches on the short-side-512 grid -- exactly
   the filter of ``mass_probe.pair_compare.datasets`` (reimplemented here with
   the sanctioned ``mass_probe.features.mask_pooling`` primitives so this module
   does not depend on the parallel pair-compare package).

No pycocotools is required: the RLE decoder is a from-scratch, validated port of
``rleFrString`` (decoded area matches the annotation ``area`` field exactly).

Splitting / pairing lives in :mod:`mass_probe.material_pair.pairs_paco`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MATERIAL_ATTR_IDS: Tuple[int, ...] = tuple(range(41, 55))

PACO_MATERIAL_NAMES: Dict[int, str] = {
    41: "stone",
    42: "wood",
    43: "rattan",
    44: "fabric",
    45: "crochet",
    46: "wool",
    47: "leather",
    48: "velvet",
    49: "metal",
    50: "paper",
    51: "plastic",
    52: "glass",
    53: "ceramic",
    54: "other(material)",
}

COMMON_MATERIALS_8: Tuple[str, ...] = (
    "wood",
    "metal",
    "glass",
    "ceramic_stone",
    "leather",
    "fabric_textile",
    "plastic",
    "rubber_foam",
)

PACO_MATERIAL_TO_COMMON: Dict[str, Optional[str]] = {
    "stone": "ceramic_stone",
    "ceramic": "ceramic_stone",
    "wood": "wood",
    "rattan": "wood",
    "fabric": "fabric_textile",
    "crochet": "fabric_textile",
    "wool": "fabric_textile",
    "velvet": "fabric_textile",
    "leather": "leather",
    "metal": "metal",
    "plastic": "plastic",
    "glass": "glass",
    "paper": None,
    "other(material)": None,
}

SHORT_SIDE: int = 512
PATCH_SIZE: int = 16
PATCH_OCCUPANCY_THRESHOLD: float = 0.5
MIN_AREA_PX: int = 1024
MIN_N_PATCHES_512: int = 4


def resized_size_512(height: int, width: int) -> Tuple[int, int]:
    """Target ``(H, W)`` after resizing the short side to 512 (long side a
    multiple of 16).  Matches ``pair_compare.datasets.resized_size_512``."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size {(height, width)!r}")
    short = min(height, width)
    scale = SHORT_SIDE / short

    def round16(value: float) -> int:
        return max(PATCH_SIZE, int(round(value * scale / PATCH_SIZE)) * PATCH_SIZE)

    if height <= width:
        return SHORT_SIDE, round16(width)
    return round16(height), SHORT_SIDE


def n_patches_512_batch(masks: np.ndarray) -> np.ndarray:
    """Number of ``>= 0.5``-occupied patches per mask on the short-side-512 grid.

    ``masks``: ``[K, H, W]`` (all the same H, W).  Uses the sanctioned
    ``mask_pooling.resize_mask_nearest`` (nearest-exact) + ``patch_occupancy``,
    so the count is identical to the pair-compare filter.
    """
    if len(masks) == 0:
        return np.zeros(0, dtype=np.int64)
    import torch

    from mass_probe.features.mask_pooling import patch_occupancy, resize_mask_nearest

    height, width = int(masks.shape[1]), int(masks.shape[2])
    out_h, out_w = resized_size_512(height, width)
    grid = (out_h // PATCH_SIZE, out_w // PATCH_SIZE)
    tensor = torch.from_numpy(np.ascontiguousarray(masks, dtype=np.float32))[:, None]
    resized = resize_mask_nearest(tensor, (out_h, out_w))
    occupancy = patch_occupancy(resized, grid)
    counts = (occupancy >= PATCH_OCCUPANCY_THRESHOLD).reshape(len(masks), -1).sum(axis=1)
    return counts.numpy().astype(np.int64)


def n_patches_512(mask: np.ndarray) -> int:
    """Single-mask wrapper of :func:`n_patches_512_batch`."""
    return int(n_patches_512_batch(mask[None])[0])


def rle_decode(counts: Any, height: int, width: int) -> np.ndarray:
    """Decode a COCO **compressed** RLE (``counts`` str/bytes) to ``[H, W]`` uint8.

    A from-scratch port of ``rleFrString`` + column-major fill.  Validated: the
    number of set pixels equals the annotation ``area`` field exactly.
    """
    s = counts.encode("ascii") if isinstance(counts, str) else bytes(counts)
    cnts: List[int] = []
    p = 0
    m = len(s)
    while p < m:
        x = 0
        k = 0
        more = 1
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    flat = np.zeros(height * width, dtype=np.uint8)
    idx = 0
    val = 0
    for c in cnts:
        if c < 0:
            c = 0
        if val:
            flat[idx : idx + c] = 1
        idx += c
        val ^= 1
    return flat.reshape((width, height)).T


def poly_decode(polygons: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray:
    """Rasterise a COCO polygon list (list of flat ``[x0,y0,x1,y1,...]``) to
    ``[H, W]`` uint8 via ``cv2.fillPoly``."""
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if poly is None or len(poly) < 6:
            continue
        pts = np.round(np.asarray(poly, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def decode_segmentation(seg: Any, height: int, width: int) -> Tuple[np.ndarray, str]:
    """Decode either a polygon (``list``) or RLE (``dict``) segmentation.

    Returns ``(mask[H, W] uint8, seg_type)`` where ``seg_type`` is ``polygon`` or
    ``rle``.
    """
    if isinstance(seg, list):
        return poly_decode(seg, height, width), "polygon"
    if isinstance(seg, dict) and "counts" in seg:
        return rle_decode(seg["counts"], height, width), "rle"
    raise ValueError(f"unrecognised segmentation of type {type(seg)!r}")


def mask_bbox_xywh(mask: np.ndarray) -> Optional[List[int]]:
    """Tight ``[x, y, w, h]`` of a binary mask, or ``None`` if empty."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x0, y0 = int(xs.min()), int(ys.min())
    return [x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1]


def single_material_id(attribute_ids: Sequence[int]) -> Optional[int]:
    """Return the single material attribute id if the annotation has **exactly
    one** (multi-label or none -> ``None``)."""
    mats = [a for a in attribute_ids if a in set(MATERIAL_ATTR_IDS)]
    return mats[0] if len(mats) == 1 else None


def annotation_is_part(ann: Dict[str, Any]) -> bool:
    """A PACO annotation is a **part** iff its ``obj_ann_id`` is not its own id
    (objects self-reference; this agrees 100% with the ``':'`` category-name
    convention)."""
    return ann["obj_ann_id"] != ann["id"]


def object_group(ann: Dict[str, Any]) -> int:
    """The object-group id -- ``obj_ann_id`` for both objects (==id) and parts
    (parent id).  Two instances with the same group must never be paired."""
    return int(ann["obj_ann_id"])


def lvis_category_of(category_name: str) -> str:
    """Object (LVIS) category of an object or part category name.

    ``"chair"`` -> ``"chair"``; ``"chair:arm"`` -> ``"chair"``.
    """
    return category_name.split(":", 1)[0]


def material_of_attribute_ids(attribute_ids: Sequence[int]) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(material_raw, material_common)`` for an annotation, or
    ``(None, None)`` if it is not single-material."""
    mid = single_material_id(attribute_ids)
    if mid is None:
        return None, None
    raw = PACO_MATERIAL_NAMES[mid]
    return raw, PACO_MATERIAL_TO_COMMON[raw]


def coco_filename(image_id: int) -> str:
    """COCO 12-digit zero-padded filename (without directory), e.g.
    ``000000149115.jpg``."""
    return f"{int(image_id):012d}.jpg"


def save_mask_png(mask: np.ndarray, path: str) -> None:
    """Write a binary mask (0/1) as an 8-bit PNG (0/255)."""
    from PIL import Image

    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)
