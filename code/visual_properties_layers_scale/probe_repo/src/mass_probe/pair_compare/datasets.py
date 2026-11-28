"""Object extraction for the pairwise-comparison probe (plan section 7.2, D2a).

Two datasets feed the depth-order (Q2) and material (Q1) tasks with real,
same-image instance masks:

* **NYU-labeled** (Hugging Face ``jagennath-hari/nyuv2`` parquet).  Each row
  carries an RGB PNG plus three ``uint16`` TIFFs -- metric depth, an NYU40
  semantic map and a per-class instance map -- linearly rescaled into the full
  ``uint16`` range.  An object is a ``(semantic class, instance number)`` pair
  (the same instance number recurs across classes, so the class is part of the
  identity); ``things`` excludes wall/floor/ceiling and the void class.
* **MOVi-A** (already on disk under ``data/raw/movi_a``).  Per-pixel depth is
  not stored, so object depth is the **analytic** camera->object euclidean
  distance read from ``metadata.json``; material is the native ``metal``/
  ``rubber`` label; the mask is ``segmentation_frame0.png == pixel_value``.

The two dataset readers share one geometry definition -- :func:`n_patches_512`,
:func:`mask_bbox_xyxy`, :func:`mask_centroid_xy` -- so the ``area >= 1024 px``
and ``n_patches_512 >= 4`` filters mean exactly the same thing for both, and the
same thing they will mean to the D3 feature extractor (short side resized to 512,
long side rounded to a multiple of the patch size 16).

Nothing here writes files; the orchestration script does the I/O.  Every
function is pure and deterministic so the tests can exercise the geometry and
the label round-trips without any dataset on disk.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

SHORT_SIDE: int = 512
PATCH_SIZE: int = 16
PATCH_OCCUPANCY_THRESHOLD: float = 0.5
MIN_AREA_PX: int = 1024
MIN_N_PATCHES_512: int = 4
DEPTH_PAIR_MIN_REL_DELTA: float = 0.05

NYU_DEPTH_SCALE: float = 1000.0
NYU_LABEL_MAX_VALUE: int = 40
NYU_INSTANCE_MAX_VALUE: int = 37
NYU_STUFF_CLASSES: Tuple[int, ...] = (0, 1, 2, 22)


def resized_size_512(height: int, width: int) -> Tuple[int, int]:
    """Target ``(H, W)`` after resizing the short side to :data:`SHORT_SIDE`.

    The long side is rounded to the nearest multiple of :data:`PATCH_SIZE`
    (plan 2.1: "short side resized to 512, long side proportional, a multiple of
    16").  Both returned dimensions are multiples of the patch size, so the
    patch grid is ``(H // 16, W // 16)`` with no fractional cells.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size {(height, width)!r}")
    short = min(height, width)
    scale = SHORT_SIDE / short

    def round16(value: float) -> int:
        return max(PATCH_SIZE, int(round(value * scale / PATCH_SIZE)) * PATCH_SIZE)

    if height <= width:
        return SHORT_SIDE, round16(width)
    return round16(height), SHORT_SIDE


def _patch_occupancy_512(masks: np.ndarray) -> np.ndarray:
    """Per-patch mask occupancy on the short-side-512 grid.

    Args:
        masks: ``[K, H, W]`` float/bool masks at native resolution.

    Returns:
        ``[K, gh, gw]`` float32 occupancy in ``[0, 1]`` where ``(gh, gw)`` is the
        512-resized patch grid; entry ``p`` is the fraction of patch ``p``
        covered by the mask.
    """
    import torch

    from mass_probe.features.mask_pooling import patch_occupancy, resize_mask_nearest

    if masks.ndim != 3:
        raise ValueError(f"masks must be [K, H, W], got shape {masks.shape}")
    height, width = int(masks.shape[1]), int(masks.shape[2])
    out_h, out_w = resized_size_512(height, width)
    grid = (out_h // PATCH_SIZE, out_w // PATCH_SIZE)

    tensor = torch.from_numpy(np.ascontiguousarray(masks, dtype=np.float32))[:, None]
    resized = resize_mask_nearest(tensor, (out_h, out_w))
    occupancy = patch_occupancy(resized, grid)
    return occupancy[:, 0].numpy()


def n_patches_512_batch(masks: np.ndarray) -> np.ndarray:
    """Number of >=0.5-occupied patches per mask on the 512 grid (plan 7.1).

    Args:
        masks: ``[K, H, W]`` masks (bool or 0/1) at native resolution.

    Returns:
        ``[K]`` int64 patch counts.
    """
    if len(masks) == 0:
        return np.zeros(0, dtype=np.int64)
    occupancy = _patch_occupancy_512(masks)
    return (occupancy >= PATCH_OCCUPANCY_THRESHOLD).reshape(len(masks), -1).sum(axis=1).astype(np.int64)


def n_patches_512(mask: np.ndarray) -> int:
    """Convenience single-mask wrapper of :func:`n_patches_512_batch`."""
    return int(n_patches_512_batch(mask[None])[0])


def mask_bbox_xyxy(mask: np.ndarray) -> Optional[List[int]]:
    """Tight ``[x1, y1, x2, y2]`` (exclusive max) of a boolean mask, or ``None``."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    y_idx = np.flatnonzero(rows)
    x_idx = np.flatnonzero(cols)
    return [int(x_idx[0]), int(y_idx[0]), int(x_idx[-1]) + 1, int(y_idx[-1]) + 1]


def mask_centroid_xy(mask: np.ndarray) -> Optional[List[float]]:
    """Pixel centroid ``[x, y]`` (column, row) of a boolean mask, or ``None``."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return [float(xs.mean()), float(ys.mean())]


def nyu_encode_label(value: np.ndarray, max_value: int) -> np.ndarray:
    """Encode a small integer label into the full ``uint16`` range (inverse of
    :func:`nyu_decode_label`)."""
    scaled = np.asarray(value, dtype=np.float64) * (65535.0 / max_value)
    return np.rint(scaled).astype(np.uint16)


def nyu_decode_label(value: np.ndarray, max_value: int) -> np.ndarray:
    """Decode a rescaled ``uint16`` label map back to small integer labels.

    ``round(v * max_value / 65535)`` -- the exact inverse used by the HF dataset
    (see ``scaling_factors.json``).  Returned as ``uint8`` (both label spaces
    fit: NYU40 <= 40, instance <= 37).
    """
    scaled = np.asarray(value, dtype=np.float64) * (max_value / 65535.0)
    return np.rint(scaled).astype(np.uint8)


def _decode_image_bytes(blob: bytes) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(io.BytesIO(blob)))


def decode_nyu_row(row: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Decode one HF parquet row into the four stored layers.

    Returns a dict with:
        ``rgb``       -- ``uint8`` ``[H, W, 3]``
        ``depth_mm``  -- ``uint16`` ``[H, W]`` (millimetres; ``/1000`` == metres)
        ``semantic``  -- ``uint8``  ``[H, W]`` NYU40 class in ``0..40``
        ``instance``  -- ``uint8``  ``[H, W]`` per-class instance id in ``0..37``
    """

    def get_bytes(field: Any) -> bytes:
        if isinstance(field, dict):
            return field["bytes"]
        return field

    rgb = _decode_image_bytes(get_bytes(row["rgb"]))
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
    rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)

    depth_mm = _decode_image_bytes(get_bytes(row["depth"])).astype(np.uint16)
    semantic = nyu_decode_label(_decode_image_bytes(get_bytes(row["semantic"])), NYU_LABEL_MAX_VALUE)
    instance = nyu_decode_label(_decode_image_bytes(get_bytes(row["instance"])), NYU_INSTANCE_MAX_VALUE)
    return {"rgb": rgb, "depth_mm": depth_mm, "semantic": semantic, "instance": instance}


def extract_nyu_objects(
    semantic: np.ndarray,
    instance: np.ndarray,
    depth_mm: np.ndarray,
    *,
    min_area_px: int = MIN_AREA_PX,
    min_n_patches: int = MIN_N_PATCHES_512,
) -> List[Dict[str, Any]]:
    """Extract usable ``things`` objects from one decoded NYU image.

    Object identity is ``(semantic class, instance number)``; ``things`` excludes
    :data:`NYU_STUFF_CLASSES`.  An object is kept when its native mask area is
    ``>= min_area_px`` **and** it occupies ``>= min_n_patches`` patches on the
    512 grid.

    Returns a list of dicts (sorted by ``(sem, inst)``) each carrying the boolean
    mask plus the metadata the object table needs.  ``depth_*`` are in metres.
    """
    if semantic.shape != instance.shape or semantic.shape != depth_mm.shape:
        raise ValueError("semantic / instance / depth shapes disagree")

    candidates: List[Tuple[int, int, np.ndarray, int]] = []
    for sem in np.unique(semantic):
        sem_i = int(sem)
        if sem_i in NYU_STUFF_CLASSES:
            continue
        sem_mask = semantic == sem
        for inst in np.unique(instance[sem_mask]):
            mask = sem_mask & (instance == inst)
            area = int(mask.sum())
            if area < min_area_px:
                continue
            candidates.append((sem_i, int(inst), mask, area))

    if not candidates:
        return []

    masks = np.stack([c[2] for c in candidates], axis=0)
    n_patches = n_patches_512_batch(masks)

    depth_m = depth_mm.astype(np.float64) / NYU_DEPTH_SCALE
    objects: List[Dict[str, Any]] = []
    for (sem_i, inst_i, mask, area), n_p in zip(candidates, n_patches):
        if int(n_p) < min_n_patches:
            continue
        vals = depth_m[mask]
        objects.append(
            {
                "obj_key": f"{sem_i}_{inst_i}",
                "semantic_class": sem_i,
                "instance_id": inst_i,
                "mask": mask,
                "area_px": area,
                "n_patches_512": int(n_p),
                "depth_mean": float(vals.mean()),
                "depth_median": float(np.median(vals)),
                "bbox_xyxy": mask_bbox_xyxy(mask),
                "centroid_xy": mask_centroid_xy(mask),
                "label_material": None,
                "depth_source": "sensor",
            }
        )
    return objects


def movi_camera_position(metadata: Dict[str, Any]) -> np.ndarray:
    """Frame-0 camera position ``[x, y, z]`` (plan 7.2 step 4).

    Prefers ``camera.positions[0]``; falls back to ``camera.position_at_frame``.
    (In the stored MOVi-A metadata the two are identical -- ``saved_frame`` is
    0.)
    """
    camera = metadata["camera"]
    if "positions" in camera and camera["positions"]:
        return np.asarray(camera["positions"][0], dtype=np.float64)
    return np.asarray(camera["position_at_frame"], dtype=np.float64)


def movi_instance_position(instance: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    """Frame-0 3-D position of a MOVi-A instance and its provenance string.

    Prefers ``positions[0]``; else ``position_at_frame``; else the centre of
    ``bbox_3d_corners`` (plan 7.2 step 4).  The provenance string is logged so
    the depth source is auditable.
    """
    if "positions" in instance and instance["positions"]:
        return np.asarray(instance["positions"][0], dtype=np.float64), "positions[0]"
    if "position_at_frame" in instance and instance["position_at_frame"] is not None:
        return np.asarray(instance["position_at_frame"], dtype=np.float64), "position_at_frame"
    corners = np.asarray(instance["bbox_3d_corners"], dtype=np.float64)
    return corners.reshape(-1, 3).mean(axis=0), "bbox_3d_corners_center"


def extract_movi_objects(
    metadata: Dict[str, Any],
    segmentation: np.ndarray,
    *,
    min_area_px: int = MIN_AREA_PX,
    min_n_patches: int = MIN_N_PATCHES_512,
) -> Tuple[List[Dict[str, Any]], str]:
    """Extract usable MOVi-A objects from one video's frame-0 metadata + seg map.

    An object is an instance whose mask (``segmentation == segmentation_pixel_
    value``) has native area ``>= min_area_px`` and ``>= min_n_patches`` patches
    on the 512 grid.  Depth is the analytic camera->object euclidean distance;
    material is ``metal`` / ``rubber``.

    Returns ``(objects, depth_source_note)`` where the note records where the 3-D
    positions came from (for the execution log, plan 7.2 step 4).
    """
    camera_pos = movi_camera_position(metadata)
    instances = metadata["instances"]

    candidates: List[Tuple[Dict[str, Any], np.ndarray, int, float, str]] = []
    for inst in instances:
        pixel_value = int(inst["segmentation_pixel_value"])
        mask = segmentation == pixel_value
        area = int(mask.sum())
        if area < min_area_px:
            continue
        obj_pos, src = movi_instance_position(inst)
        depth = float(np.linalg.norm(camera_pos - obj_pos))
        candidates.append((inst, mask, area, depth, src))

    if not candidates:
        return [], "no-usable-instances"

    masks = np.stack([c[1] for c in candidates], axis=0)
    n_patches = n_patches_512_batch(masks)

    objects: List[Dict[str, Any]] = []
    sources = set()
    for (inst, mask, area, depth, src), n_p in zip(candidates, n_patches):
        if int(n_p) < min_n_patches:
            continue
        sources.add(src)
        objects.append(
            {
                "obj_key": f"inst{int(inst['instance_index']):02d}",
                "instance_index": int(inst["instance_index"]),
                "segmentation_pixel_value": int(inst["segmentation_pixel_value"]),
                "mask": mask,
                "area_px": area,
                "n_patches_512": int(n_p),
                "depth_mean": depth,
                "depth_median": depth,
                "bbox_xyxy": mask_bbox_xyxy(mask),
                "centroid_xy": mask_centroid_xy(mask),
                "label_material": str(inst["material"]),
                "depth_source": "analytic",
            }
        )
    return objects, ";".join(sorted(sources)) if sources else "no-usable-instances"


def load_movi_metadata(video_dir: PathLike) -> Dict[str, Any]:
    """Read a MOVi-A video ``metadata.json``."""
    return json.loads((Path(video_dir) / "metadata.json").read_text(encoding="utf-8"))


def load_movi_segmentation(video_dir: PathLike, metadata: Dict[str, Any]) -> np.ndarray:
    """Read a MOVi-A ``segmentation_frame0.png`` as an ``int32`` id map."""
    from PIL import Image

    seg_path = Path(video_dir) / str(metadata["saved_files"]["segmentation"])
    return np.asarray(Image.open(seg_path), dtype=np.int32)


__all__ = [
    "DEPTH_PAIR_MIN_REL_DELTA",
    "MIN_AREA_PX",
    "MIN_N_PATCHES_512",
    "NYU_DEPTH_SCALE",
    "NYU_INSTANCE_MAX_VALUE",
    "NYU_LABEL_MAX_VALUE",
    "NYU_STUFF_CLASSES",
    "PATCH_OCCUPANCY_THRESHOLD",
    "PATCH_SIZE",
    "SHORT_SIDE",
    "decode_nyu_row",
    "extract_movi_objects",
    "extract_nyu_objects",
    "load_movi_metadata",
    "load_movi_segmentation",
    "mask_bbox_xyxy",
    "mask_centroid_xy",
    "movi_camera_position",
    "movi_instance_position",
    "n_patches_512",
    "n_patches_512_batch",
    "nyu_decode_label",
    "nyu_encode_label",
    "resized_size_512",
]
