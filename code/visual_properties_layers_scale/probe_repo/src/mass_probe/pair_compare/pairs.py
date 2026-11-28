"""Dataset-agnostic pair construction for the pairwise-comparison probe (D2a).

Given the usable objects of a single image, this module builds the two pair
tables of plan section 7.1:

* **Q1 (material, symmetric)** -- label ``1`` if the two objects share a
  material, else ``0``.  Same/diff pairs are balanced per image and capped at
  ``K`` (plan 7.1: "Q1 same/diff balanced per image").
* **Q2 (depth order, antisymmetric)** -- label ``1`` if ``a`` is closer than
  ``b`` (smaller depth), else ``0``.  Pairs whose relative depth gap
  ``|d_a - d_b| / max(d_a, d_b)`` is below
  :data:`~mass_probe.pair_compare.datasets.DEPTH_PAIR_MIN_REL_DELTA` are *not*
  put in the binary table; they are returned separately with ``label = -1`` for
  a future three-class version (plan 7.2 step 3).

Two properties are load-bearing and are guaranteed here, not left to chance:

1. **No split leakage.**  The split is a pure function of ``image_id`` (or, for
   MOVi-A, the reused video-level split), so both members of every pair -- being
   in the same image -- are always in the same split.
2. **``a`` is not systematically the closer / same object.**  For every
   unordered pair a seeded fair coin decides the ``(a, b)`` order *independently*
   of the geometry, so ``P(label = 1)`` is 0.5 in expectation.  The coin outcome
   is stored in ``seed_order`` so the ordering is auditable and reproducible.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mass_probe.pair_compare.datasets import DEPTH_PAIR_MIN_REL_DELTA

SPLIT_SEED: int = 20260908
SPLIT_BUCKETS: Tuple[int, int] = (80, 90)
ORDER_SEED: int = 20260908
PAIRS_PER_IMAGE_MAX: int = 20

__all__ = [
    "ORDER_SEED",
    "PAIRS_PER_IMAGE_MAX",
    "SPLIT_BUCKETS",
    "SPLIT_SEED",
    "build_q1_material_pairs",
    "build_q2_depth_pairs",
    "image_split",
    "image_split_bucket",
]


def image_split_bucket(image_id: str, seed: int = SPLIT_SEED) -> int:
    """Stable ``0..99`` hash bucket of ``image_id`` (SHA-256, seeded).

    Deliberately SHA-256 of ``f"{seed}:{image_id}"`` and not Python's salted
    ``hash()`` -- the split must be identical across processes and runs.
    """
    digest = hashlib.sha256(f"{seed}:{image_id}".encode("utf-8")).hexdigest()
    return int(digest, 16) % 100


def image_split(image_id: str, seed: int = SPLIT_SEED, buckets: Tuple[int, int] = SPLIT_BUCKETS) -> str:
    """Map ``image_id`` to ``"train"`` / ``"val"`` / ``"test"`` (80/10/10)."""
    train_max, val_max = buckets
    bucket = image_split_bucket(image_id, seed)
    if bucket < train_max:
        return "train"
    if bucket < val_max:
        return "val"
    return "test"


def _order_rng(image_id: str, task: str, seed: int = ORDER_SEED) -> np.random.Generator:
    """Per-image, per-task deterministic RNG for a/b ordering and truncation."""
    digest = hashlib.sha256(f"{seed}:{task}:{image_id}".encode("utf-8")).hexdigest()[:16]
    return np.random.default_rng(int(digest, 16))


def _ordered_ab(i: int, j: int, rng: np.random.Generator) -> Tuple[int, int, int]:
    """Return ``(obj_a, obj_b, seed_order)`` for the unordered pair ``{i, j}``.

    ``seed_order == 1`` means the pair was swapped relative to the canonical
    ``i < j`` order, so ``a`` is not systematically the lower-indexed object.
    """
    swap = int(rng.integers(0, 2))
    return (j, i, 1) if swap else (i, j, 0)


def build_q2_depth_pairs(
    image_id: str,
    objects: Sequence[Dict[str, Any]],
    split: str,
    *,
    k_max: int = PAIRS_PER_IMAGE_MAX,
    min_rel_delta: float = DEPTH_PAIR_MIN_REL_DELTA,
    split_holdout: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    order_seed: int = ORDER_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Build one image's Q2 (depth-order) pairs.

    Args:
        objects: usable objects, each a dict with ``obj_id`` and ``depth_mean``.
        split: the image's split (``train`` / ``val`` / ``test``).
        k_max: per-image cap applied to the *binary* pairs only.

    Returns:
        ``(binary_pairs, same_depth_pairs, raw_stats)``.  ``binary_pairs`` are
        the kept ``label in {0, 1}`` rows (<= ``k_max``); ``same_depth_pairs``
        are all ``label = -1`` rows (relative gap below ``min_rel_delta``);
        ``raw_stats`` reports pre-truncation counts.
    """
    extra = extra or {}
    rng = _order_rng(image_id, "q2", order_seed)

    binary: List[Dict[str, Any]] = []
    same_depth: List[Dict[str, Any]] = []
    n = len(objects)
    for i in range(n):
        for j in range(i + 1, n):
            obj_a, obj_b, seed_order = _ordered_ab(i, j, rng)
            depth_a = float(objects[obj_a]["depth_mean"])
            depth_b = float(objects[obj_b]["depth_mean"])
            denom = max(depth_a, depth_b)
            delta_rel = abs(depth_a - depth_b) / denom if denom > 0 else 0.0
            row = {
                "pair_id": f"{image_id}#{objects[obj_a]['obj_id']}#{objects[obj_b]['obj_id']}",
                "image_id": image_id,
                "obj_a": objects[obj_a]["obj_id"],
                "obj_b": objects[obj_b]["obj_id"],
                "label": (1 if depth_a < depth_b else 0) if delta_rel >= min_rel_delta else -1,
                "delta_rel": float(delta_rel),
                "split": split,
                "split_holdout": split_holdout,
                "seed_order": seed_order,
                **extra,
            }
            (binary if delta_rel >= min_rel_delta else same_depth).append(row)

    raw_stats = {
        "raw_binary": len(binary),
        "raw_same_depth": len(same_depth),
        "raw_label1": sum(1 for r in binary if r["label"] == 1),
        "raw_label0": sum(1 for r in binary if r["label"] == 0),
    }

    kept = binary
    if len(binary) > k_max:
        idx = np.sort(rng.choice(len(binary), size=k_max, replace=False))
        kept = [binary[t] for t in idx]
    return kept, same_depth, raw_stats


def build_q1_material_pairs(
    image_id: str,
    objects: Sequence[Dict[str, Any]],
    split: str,
    *,
    k_max: int = PAIRS_PER_IMAGE_MAX,
    split_holdout: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    order_seed: int = ORDER_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build one image's Q1 (same-material?) pairs, balanced same/diff.

    Args:
        objects: usable objects, each with ``obj_id`` and ``label_material``.

    Returns:
        ``(pairs, raw_stats)``.  ``pairs`` hold an equal number of same- and
        diff-material rows (``label 1`` / ``0``), at most ``k_max`` total;
        ``raw_stats`` reports the pre-balance/pre-truncation same/diff counts.
    """
    extra = extra or {}
    rng = _order_rng(image_id, "q1", order_seed)

    same: List[Dict[str, Any]] = []
    diff: List[Dict[str, Any]] = []
    n = len(objects)
    for i in range(n):
        for j in range(i + 1, n):
            obj_a, obj_b, seed_order = _ordered_ab(i, j, rng)
            mat_a = objects[obj_a]["label_material"]
            mat_b = objects[obj_b]["label_material"]
            label = 1 if mat_a == mat_b else 0
            row = {
                "pair_id": f"{image_id}#{objects[obj_a]['obj_id']}#{objects[obj_b]['obj_id']}",
                "image_id": image_id,
                "obj_a": objects[obj_a]["obj_id"],
                "obj_b": objects[obj_b]["obj_id"],
                "label": label,
                "delta_rel": float("nan"),
                "split": split,
                "split_holdout": split_holdout,
                "seed_order": seed_order,
                **extra,
            }
            (same if label == 1 else diff).append(row)

    raw_stats = {"raw_same": len(same), "raw_diff": len(diff)}

    per_class = min(len(same), len(diff), k_max // 2)
    if per_class == 0:
        return [], raw_stats

    def _sample(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(rows) == per_class:
            return rows
        idx = np.sort(rng.choice(len(rows), size=per_class, replace=False))
        return [rows[t] for t in idx]

    kept = _sample(same) + _sample(diff)
    return kept, raw_stats
