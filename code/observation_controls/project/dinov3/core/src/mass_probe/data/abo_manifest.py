"""ABO real-product apparent-mass manifest (mirror of ``movi_manifest.py`` for
the ABO Task-T0 experiment; see ``plans/abo_apparent_mass_probe_execution_plan.md``).

**v2 — mass136_dataset (50 categories).**  Turns the user's third-generation
ABO ``mass136_dataset`` (one directory ``<CATEGORY>/<image_id>/`` per SAM3-
segmented product image, holding ``orig.jpg`` + ``mask.png`` + ``mass.txt`` +
``meta.json``) into **one row per unique ``image_id``**, the sample unit of the
ABO apparent-mass probe.  Unlike MOVi-A this is a *static real image* dataset:
the mask is an external SAM3 foreground mask (not a segmentation-id map) and the
mass is a real (seller-spec) weight, not a 12-value deterministic function.

What changed from v1 (``mass_material_dataset``, 8 categories):

* Input is ``mass136_dataset/_manifest.csv`` whose columns are
  ``category, image_id, item_id, prompt, mass_kg, num_instances, main_score,
  fg_ratio, status, src_rel_path`` — there is **no material field** and **no
  split/log column**.  M4 (material held-out) is therefore dropped; the
  generalization test is carried entirely by M5 (49-way leave-one-category-out).
* ``PRODUCT_TYPE_LABELS`` is the 50 categories present, cross-checked against the
  data.  The M0 nuisance one-hot has no material block; instead it gains
  ``num_instances`` (many listings are a *set* of identical items — paired
  earrings, flatware sets — whose mask covers the whole group and whose mass is
  the group's spec weight, so the pair is kept and the count is a nuisance).
* Images are ``orig.jpg`` (not ``.png``).
* De-duplication by ``image_id`` is a no-op here (every ``image_id`` is unique in
  mass136), but the machinery and the ``n_images_crossing_splits == 0`` assertion
  are kept so the leak-free guarantee is enforced by construction regardless.

Geometry / colour nuisance features are computed from the **native** ``orig.jpg``
(scale-free fractions), while ``effective_patch_area`` is computed on the
**letterboxed 256x256** image so it matches exactly what ``extract_abo`` pools.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "ABO_DATASET_NAME",
    "AboFilters",
    "PRODUCT_TYPE_LABELS",
    "SPLIT_BUCKETS",
    "build_abo_manifest",
    "letterbox_to_square",
    "load_manifest",
    "manifest_summary",
    "nuisance_columns",
    "nuisance_matrix",
    "split_bucket",
]

PathLike = Union[str, Path]

ABO_DATASET_NAME = "abo"
SPLIT_BUCKETS: Tuple[int, int] = (80, 90)

PRODUCT_TYPE_LABELS: Tuple[str, ...] = (
    "BACKPACK",
    "BED",
    "BED_FRAME",
    "BOOT",
    "BRACELET",
    "CABINET",
    "CELLULAR_PHONE_CASE",
    "CHAIR",
    "CLOCK",
    "DESK",
    "DISHWARE_PLACE_SETTING",
    "DRESSER",
    "DUTCH_OVENS",
    "EARRING",
    "FINEEARRING",
    "FINENECKLACEBRACELETANKLET",
    "FINEOTHER",
    "FINERING",
    "FLATWARE",
    "FURNITURE_COVER",
    "HANDBAG",
    "HEADBOARD",
    "HEADPHONES",
    "HOME_MIRROR",
    "LAMP",
    "LIGHT_FIXTURE",
    "LOCK",
    "MULTIPORT_HUB",
    "NECKLACE",
    "NUTRITIONAL_SUPPLEMENT",
    "OTTOMAN",
    "PILLOW",
    "PROTEIN_SUPPLEMENT_POWDER",
    "RING",
    "RUG",
    "SANDAL",
    "SCREEN_PROTECTOR",
    "SHELF",
    "SHOES",
    "SPEAKERS",
    "STOOL_SEATING",
    "STORAGE_BINDER",
    "SUITCASE",
    "TABLE",
    "TOWEL_HOLDER",
    "TRASH_CAN",
    "WALLET",
    "WINDOW_SHADE",
    "WINE",
    "WRENCH",
)

_GEOMETRY_COLOR_NUISANCE: Tuple[str, ...] = (
    "nuisance_mask_area_frac",
    "nuisance_bbox_w_frac",
    "nuisance_bbox_h_frac",
    "nuisance_bbox_area_frac",
    "nuisance_aspect",
    "nuisance_mean_r",
    "nuisance_mean_g",
    "nuisance_mean_b",
    "nuisance_std_r",
    "nuisance_std_g",
    "nuisance_std_b",
    "nuisance_log_num_instances",
)


def nuisance_columns() -> Tuple[str, ...]:
    """Fixed M0 design-matrix column order: geometry+colour+num_instances, then PT 1-hot."""
    return _GEOMETRY_COLOR_NUISANCE + tuple(f"nuisance_pt_{p}" for p in PRODUCT_TYPE_LABELS)


@dataclass(frozen=True)
class AboFilters:
    """Row-validity filters (recorded, not silently applied)."""

    min_effective_patch_area: float = 4.0
    require_finite_positive_mass: bool = True
    min_fg_ratio: float = 0.02
    max_fg_ratio: float = 0.90
    min_sam3_score: float = 0.5


def split_bucket(key: str) -> int:
    """Stable 0-99 SHA-256 hash bucket of an image key (process-salt free)."""
    return int(hashlib.sha256(str(key).encode("utf-8")).hexdigest(), 16) % 100


def assign_split(key: str, buckets: Tuple[int, int] = SPLIT_BUCKETS) -> str:
    train_max, val_max = buckets
    bucket = split_bucket(key)
    if bucket < train_max:
        return "train"
    if bucket < val_max:
        return "val"
    return "test"


def letterbox_to_square(arr: np.ndarray, fill: float) -> np.ndarray:
    """Pad an ``[H, W]`` or ``[H, W, C]`` array to a centred ``S x S`` square (S=max(H,W)).

    Aspect ratio is preserved; the RGB stream is padded with ``fill`` (white=255
    for ABO's white catalog background), the mask with ``0``.  The downstream
    256x256 resize of a square image therefore introduces no distortion.
    """
    h, w = arr.shape[:2]
    s = max(h, w)
    if arr.ndim == 3:
        out = np.full((s, s, arr.shape[2]), fill, dtype=arr.dtype)
    else:
        out = np.full((s, s), fill, dtype=arr.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr
    return out


def _effective_patch_area_256(mask_native: np.ndarray, grid_hw: Tuple[int, int] = (16, 16)) -> float:
    """Effective patch area of a native mask after letterbox->256 (matches extraction)."""
    import torch

    from mass_probe.features.mask_pooling import patch_occupancy, resize_mask_nearest

    square = letterbox_to_square((mask_native > 0).astype(np.float32), fill=0)
    t = torch.from_numpy(square)[None, None]
    t256 = resize_mask_nearest(t, (256, 256), mode="nearest-exact")
    occ = patch_occupancy(t256, grid_hw)
    return float(occ.sum().item())


def _one_hot(value: str, vocab: Sequence[str]) -> Dict[str, float]:
    return {v: (1.0 if value == v else 0.0) for v in vocab}


def build_abo_manifest(
    raw_manifest_csv: PathLike,
    dataset_root: PathLike,
    out_path: Optional[PathLike] = None,
    filters: Optional[AboFilters] = None,
    buckets: Tuple[int, int] = SPLIT_BUCKETS,
) -> "pd.DataFrame":
    """Build the de-duplicated, leak-free ABO manifest from ``mass136_dataset``.

    Args:
        raw_manifest_csv: ``mass136_dataset/_manifest.csv`` (2145 rows).
        dataset_root: directory holding ``<CATEGORY>/<image_id>/{orig.jpg,mask.png}``.
        out_path: parquet destination (nothing written when ``None``).
        filters / buckets: validity filters and the split thresholds.

    Returns:
        A DataFrame, one row per unique ``image_id``, ordered by ``image_id`` with
        a contiguous ``row_id``.  Invalid rows are kept (``df[df.valid]`` downstream).
    """
    import pandas as pd
    from PIL import Image

    filters = filters or AboFilters()
    root = Path(dataset_root)
    raw = pd.read_csv(raw_manifest_csv, dtype=str)

    seen = set(raw["category"].unique())
    known = set(PRODUCT_TYPE_LABELS)
    if seen - known:
        raise ValueError(f"mass136 has categories not in PRODUCT_TYPE_LABELS: {sorted(seen - known)}")

    mass_ambiguity_ratio = 1.10
    raw["_order"] = np.arange(len(raw))
    raw["_mass"] = raw["mass_kg"].astype(float)
    mass_agg = raw.groupby("image_id")["_mass"].agg(["median", "min", "max"])
    dedup = raw.sort_values("_order").drop_duplicates("image_id", keep="first").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, r in dedup.iterrows():
        image_id = str(r["image_id"])
        product_type = str(r["category"])
        mass_kg = float(mass_agg.loc[image_id, "median"])
        mass_spread = float(mass_agg.loc[image_id, "max"]) / max(float(mass_agg.loc[image_id, "min"]), 1e-9)
        num_instances = int(float(r["num_instances"])) if r.get("num_instances") not in (None, "") else 1
        key = image_id
        split = assign_split(key, buckets)

        sample_dir = root / product_type / image_id
        rgb_path = sample_dir / "orig.jpg"
        mask_path = sample_dir / "mask.png"

        reasons: List[str] = []
        eff_area = float("nan")
        mask_area_frac = bbox_w = bbox_h = bbox_area = aspect = float("nan")
        mean_rgb = np.full(3, np.nan)
        std_rgb = np.full(3, np.nan)

        if not (rgb_path.is_file() and mask_path.is_file()):
            reasons.append("missing_image_or_mask")
        else:
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            if mask.shape != rgb.shape[:2]:
                reasons.append("image_mask_size_mismatch")
            else:
                H, W = mask.shape
                fg = mask > 127
                n_fg = int(fg.sum())
                mask_area_frac = n_fg / float(H * W)
                if n_fg > 0:
                    ys, xs = np.nonzero(fg)
                    bh = ys.max() - ys.min() + 1
                    bw = xs.max() - xs.min() + 1
                    bbox_h, bbox_w = bh / float(H), bw / float(W)
                    bbox_area = bbox_h * bbox_w
                    aspect = float(bw) / float(bh) if bh > 0 else float("nan")
                    px = rgb[fg].astype(np.float64) / 255.0
                    mean_rgb, std_rgb = px.mean(axis=0), px.std(axis=0)
                eff_area = _effective_patch_area_256(mask)

        if filters.require_finite_positive_mass and not (np.isfinite(mass_kg) and mass_kg > 0):
            reasons.append("non_finite_mass")
        if mass_spread > mass_ambiguity_ratio:
            reasons.append("ambiguous_mass_across_variants")
        if np.isfinite(eff_area) and eff_area < filters.min_effective_patch_area:
            reasons.append("effective_patch_area_below_min")
        fg_ratio = float(r["fg_ratio"]) if r.get("fg_ratio") not in (None, "") else float("nan")
        if np.isfinite(fg_ratio) and not (filters.min_fg_ratio <= fg_ratio <= filters.max_fg_ratio):
            reasons.append("fg_ratio_out_of_range")
        main_score = float(r["main_score"]) if r.get("main_score") not in (None, "") else float("nan")
        if np.isfinite(main_score) and main_score < filters.min_sam3_score:
            reasons.append("sam3_score_below_min")
        if product_type not in PRODUCT_TYPE_LABELS:
            reasons.append(f"unknown_product_type:{product_type}")

        rec: Dict[str, Any] = {
            "sample_id": f"{ABO_DATASET_NAME}/{product_type}/{image_id}",
            "dataset_name": ABO_DATASET_NAME,
            "image_id": image_id,
            "item_id": str(r["item_id"]),
            "product_type": product_type,
            "num_instances": num_instances,
            "split": split,
            "split_bucket": split_bucket(key),
            "group_key": image_id,
            "target_mass_kg": mass_kg,
            "target_log2_mass": float(np.log2(mass_kg)) if mass_kg > 0 else float("nan"),
            "mass_spread_ratio": float(mass_spread),
            "rgb_path": str(rgb_path.relative_to(root)),
            "mask_path": str(mask_path.relative_to(root)),
            "sam3_score": main_score,
            "fg_ratio": fg_ratio,
            "effective_patch_area": eff_area,
            "nuisance_mask_area_frac": float(mask_area_frac),
            "nuisance_bbox_w_frac": float(bbox_w),
            "nuisance_bbox_h_frac": float(bbox_h),
            "nuisance_bbox_area_frac": float(bbox_area),
            "nuisance_aspect": float(aspect),
            "nuisance_mean_r": float(mean_rgb[0]),
            "nuisance_mean_g": float(mean_rgb[1]),
            "nuisance_mean_b": float(mean_rgb[2]),
            "nuisance_std_r": float(std_rgb[0]),
            "nuisance_std_g": float(std_rgb[1]),
            "nuisance_std_b": float(std_rgb[2]),
            "nuisance_log_num_instances": float(np.log1p(num_instances)),
            "valid": not reasons,
            "invalid_reason": ";".join(reasons) if reasons else None,
        }
        for p, v in _one_hot(product_type, PRODUCT_TYPE_LABELS).items():
            rec[f"nuisance_pt_{p}"] = v
        rows.append(rec)

    frame = pd.DataFrame(rows).sort_values("image_id", kind="stable").reset_index(drop=True)
    frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int64))

    crossing = int((frame.groupby("group_key")["split"].nunique() > 1).sum())
    if crossing != 0:
        raise RuntimeError(f"{crossing} image_ids cross splits after dedup — split is not a pure function of the key")

    if out_path is not None:
        from mass_probe.utils.io import write_parquet

        write_parquet(out_path, frame)
    return frame


def load_manifest(path: PathLike) -> "pd.DataFrame":
    """Read an ABO manifest parquet, checking ``row_id`` is still contiguous 0..N-1."""
    from mass_probe.utils.io import read_parquet

    frame = read_parquet(path)
    expected = np.arange(len(frame), dtype=np.int64)
    if not np.array_equal(np.asarray(frame["row_id"], dtype=np.int64), expected):
        raise ValueError(f"{path}: row_id is not contiguous 0..{len(frame) - 1}; feature-store alignment void")
    return frame


def nuisance_matrix(frame: "pd.DataFrame") -> np.ndarray:
    """The M0 design matrix in :func:`nuisance_columns` order; raises on missing/non-finite."""
    cols = list(nuisance_columns())
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"manifest missing nuisance columns: {missing}")
    matrix = frame.loc[:, cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        bad = np.argwhere(~np.isfinite(matrix))
        r, c = bad[0]
        raise ValueError(f"nuisance features have {len(bad)} non-finite entries; first at row {r}, col {cols[c]}")
    return matrix


def manifest_summary(frame: "pd.DataFrame") -> Dict[str, Any]:
    valid = frame[frame["valid"]]
    return {
        "n_rows_total": int(len(frame)),
        "n_rows_valid": int(len(valid)),
        "n_images_unique": int(frame["image_id"].nunique()),
        "rows_per_split": {k: int(v) for k, v in valid.groupby("split").size().items()},
        "rows_per_product_type": {k: int(v) for k, v in valid.groupby("product_type").size().items()},
        "n_images_crossing_splits": int((frame.groupby("group_key")["split"].nunique() > 1).sum()),
        "invalid_reason_counts": {
            str(k): int(v)
            for k, v in frame.loc[~frame["valid"], "invalid_reason"]
            .fillna("unknown")
            .str.split(";")
            .explode()
            .value_counts()
            .items()
        },
        "log2_mass_range": [float(valid["target_log2_mass"].min()), float(valid["target_log2_mass"].max())],
        "mass_kg_range": [float(valid["target_mass_kg"].min()), float(valid["target_mass_kg"].max())],
    }
