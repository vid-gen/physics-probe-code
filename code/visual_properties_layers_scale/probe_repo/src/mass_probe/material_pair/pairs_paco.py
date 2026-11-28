"""PACO-specific pair construction for the material-pair probe (plan M2 step e).

:mod:`mass_probe.material_pair.pairs` (built by M1 for ABO) pairs objects
*across images* only -- every ABO photo is one object, so ``image_id`` *is* the
instance.  PACO-LVIS is different: one COCO photo holds **many** object and part
instances, so this module has to

* build **same-image** pairs (two masks of one photo) *and* **cross-image**
  pairs, tagged by the ``same_image`` column;
* respect the **object-group** no-leakage rule -- an instance is never paired
  with another instance of the **same object group** ``obj_ann_id`` (which is
  the object's own annotation id for an object, and the parent object's id for a
  part).  That single rule forbids, in one stroke, (a) a part vs its parent
  object, (b) two parts of the same object, and (c) an object vs its own part
  (plan M2 invariant: "a part is never paired with its parent object; in same-image pairs the two ends must not be two parts
  of the same object, nor a part and that object itself").

The **split / seed / fold conventions are reused verbatim** from
:mod:`mass_probe.material_pair.pairs` (``PAIR_SEED``, ``MATERIALS_8``,
``S2_FOLDS``, :func:`image_split`, :func:`material_fold`) so ABO and PACO share
one held-out-material partition for the M6 cross-dataset transfer.

.. note::
   **Split ratio.**  The plan (section 1.4) and the M1 config both specify a
   ``70/10/20`` train/val/test image-hash split.  M1's ``pairs.py`` default
   ``SPLIT_BUCKETS = (70, 90)`` actually realises ``70/20/10`` (val 20 / test
   10); that looks like a bug relative to both the plan and M1's own
   ``split_s1.ratios: [70, 10, 20]``.  This module does **not** edit M1's file;
   it calls the shared :func:`image_split` with the plan-faithful buckets
   :data:`SPLIT_BUCKETS_70_10_20` = ``(70, 80)``.  The discrepancy is recorded
   as a deviation in the material-pair execution log.

Six invariants are guaranteed here and checked by
``tests/test_material_pair_paco.py``:

1. **No split leakage** -- both ends of a pair are in the same ``subset``
   (the split is a pure function of ``image_id``).
2. **Same/diff 1:1 balance** for every balanceable group (S1, S3, S2
   ``train``/``val`` and the ``seen_seen`` / ``unseen_unseen`` test kinds; the
   negative-only ``seen_unseen`` kind is exempt, as in M1).
3. **S3 is category-controlled** -- both ends share ``lvis_category``.
4. **S2 holds materials out** -- fold ``f`` never trains/vals on a held-out
   material; test pairs are tagged ``unseen_unseen`` / ``seen_seen`` /
   ``seen_unseen``.
5. **No object-group leakage** -- no pair joins two instances of the same
   object group.  PACO ann_ids are namespaced *per split json*, so the object
   group's true identity is the composite ``(image_id, obj_ann_id)`` (and an
   instance's is ``(image_id, ann_id)``): the same bare ``obj_ann_id`` can recur
   on two different images as two different objects, which is a valid cross-image
   pair.  Cross-image pairs differ in ``image_id`` (hence in composite group) by
   construction, and same-image pairs enforce a different ``obj_ann_id``, so no
   pair shares ``(image_id, obj_ann_id)``.
6. **S2 test images disjoint from the fold's train/val images** -- for every
   fold ``S2_f*``, no ``image_id`` appearing in a ``test`` pair also appears in a
   ``train``/``val`` pair.  PACO photos are multi-instance, so a held-out
   instance's *scene* must not have been seen at train time via its sibling
   instances; every S2 subset is therefore built from its own image-hash bucket
   only (train/val from ``split_s1 in {train, val}``, all test kinds from
   ``split_s1 == test``).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mass_probe.material_pair.pairs import (
    K_PER_IMAGE,
    MATERIALS_8,
    PAIR_SEED,
    S1_LIMITS,
    S2_FOLDS,
    S2_LIMITS,
    S2_TEST_KIND_LIMIT,
    S3_LIMITS,
    image_split,
    material_fold,
)

SPLIT_BUCKETS_70_10_20: Tuple[int, int] = (70, 80)

SAME_IMAGE_K_PER_IMAGE: int = K_PER_IMAGE

PAIR_COLUMNS: Tuple[str, ...] = (
    "split_name",
    "subset",
    "test_kind",
    "same_image",
    "image_id_a",
    "image_id_b",
    "ann_id_a",
    "ann_id_b",
    "obj_ann_id_a",
    "obj_ann_id_b",
    "is_part_a",
    "is_part_b",
    "material_a",
    "material_b",
    "material_raw_a",
    "material_raw_b",
    "lvis_category_a",
    "lvis_category_b",
    "product_type_a",
    "product_type_b",
    "label",
    "seed_order",
    "fold",
    "pair_id",
)

__all__ = [
    "PAIR_COLUMNS",
    "SAME_IMAGE_K_PER_IMAGE",
    "SPLIT_BUCKETS_70_10_20",
    "build_all_paco_pairs",
    "build_s1_paco_pairs",
    "build_s2_fold_paco_pairs",
    "build_s3_paco_pairs",
    "paco_image_split",
]


def paco_image_split(image_id: Any, seed: int = PAIR_SEED) -> str:
    """70/10/20 image-hash split (plan-faithful), reusing the shared hash logic."""
    return image_split(str(image_id), seed=seed, buckets=SPLIT_BUCKETS_70_10_20)


def _group_rng(*parts: object, seed: int = PAIR_SEED) -> np.random.Generator:
    """Stable ``np.random.Generator`` keyed by group identity (PACO namespace)."""
    key = ":".join(["PACO", str(seed), *(str(p) for p in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return np.random.default_rng(int(digest, 16))


def _match(
    items: Sequence[Dict[str, Any]],
    idxs: Sequence[int],
    group_key: Callable[[int], object],
    accept: Callable[[int, int], bool],
    per_budget: int,
    rng: np.random.Generator,
    *,
    max_rounds: int,
) -> List[Tuple[int, int]]:
    """Match items into unordered pairs.

    Within each ``group_key`` bucket the eligible indices are shuffled and paired
    consecutively; a pair is kept iff ``accept(i, j)`` holds, neither endpoint is
    over ``per_budget`` appearances, and the unordered pair is new.  Several
    rounds (re-shuffles) recover pairs skipped by ``accept``.  ``O(n * rounds)``.
    """
    groups: Dict[object, List[int]] = defaultdict(list)
    for i in idxs:
        groups[group_key(i)].append(i)

    budget: Dict[int, int] = dict.fromkeys(idxs, per_budget)
    seen: set = set()
    pairs: List[Tuple[int, int]] = []
    for _ in range(max_rounds):
        made = False
        for key in sorted(groups, key=str):
            elig = [i for i in groups[key] if budget[i] > 0]
            if len(elig) < 2:
                continue
            rng.shuffle(elig)
            for a in range(0, len(elig) - 1, 2):
                i, j = elig[a], elig[a + 1]
                if budget[i] <= 0 or budget[j] <= 0:
                    continue
                if not accept(i, j):
                    continue
                fk = (i, j) if i < j else (j, i)
                if fk in seen:
                    continue
                seen.add(fk)
                pairs.append(fk)
                budget[i] -= 1
                budget[j] -= 1
                made = True
        if not made:
            break
    return pairs


def _balance_and_cap(
    same: List[Tuple[int, int]],
    diff: List[Tuple[int, int]],
    limit: int,
    rng: np.random.Generator,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Subsample to an equal number of same/diff pairs, total <= ``limit``."""
    n = min(len(same), len(diff), max(limit // 2, 0))
    if n == 0:
        return [], []

    def _take(pool: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if len(pool) == n:
            return list(pool)
        sel = np.sort(rng.choice(len(pool), size=n, replace=False))
        return [pool[t] for t in sel]

    return _take(same), _take(diff)


def _emit(
    items: Sequence[Dict[str, Any]],
    same: List[Tuple[int, int]],
    diff: List[Tuple[int, int]],
    *,
    split_name: str,
    subset: str,
    test_kind: str,
    same_image: bool,
    fold: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Turn (i, j) index pairs into fully tagged rows with a seeded a/b coin."""
    rows: List[Dict[str, Any]] = []
    for label, pool in ((1, same), (0, diff)):
        for i, j in pool:
            swap = int(rng.integers(0, 2))
            ia, ib = (j, i) if swap else (i, j)
            a, b = items[ia], items[ib]
            rows.append(
                {
                    "split_name": split_name,
                    "subset": subset,
                    "test_kind": test_kind,
                    "same_image": bool(same_image),
                    "image_id_a": a["image_id"],
                    "image_id_b": b["image_id"],
                    "ann_id_a": a["ann_id"],
                    "ann_id_b": b["ann_id"],
                    "obj_ann_id_a": a["obj_ann_id"],
                    "obj_ann_id_b": b["obj_ann_id"],
                    "is_part_a": bool(a["is_part"]),
                    "is_part_b": bool(b["is_part"]),
                    "material_a": a["material"],
                    "material_b": b["material"],
                    "material_raw_a": a["material_raw"],
                    "material_raw_b": b["material_raw"],
                    "lvis_category_a": a["lvis_category"],
                    "lvis_category_b": b["lvis_category"],
                    "product_type_a": a["lvis_category"],
                    "product_type_b": b["lvis_category"],
                    "label": label,
                    "seed_order": swap,
                    "fold": fold,
                    "pair_id": f"{split_name}:{subset}:{test_kind}:"
                    f"{'SI' if same_image else 'CI'}:{a['ann_id']}#{b['ann_id']}",
                }
            )
    return rows


def _cross_image(items: Sequence[Dict[str, Any]]) -> Callable[[int, int], bool]:
    def ok(i: int, j: int) -> bool:
        return items[i]["image_id"] != items[j]["image_id"]

    return ok


def _same_image_diff_group(items: Sequence[Dict[str, Any]]) -> Callable[[int, int], bool]:
    def ok(i: int, j: int) -> bool:
        return (
            items[i]["image_id"] == items[j]["image_id"]
            and items[i]["obj_ann_id"] != items[j]["obj_ann_id"]
        )

    return ok


def _and(*preds: Callable[[int, int], bool]) -> Callable[[int, int], bool]:
    def ok(i: int, j: int) -> bool:
        return all(p(i, j) for p in preds)

    return ok


def _diff_material(items: Sequence[Dict[str, Any]], endpoint_ok: Optional[Callable[[str, str], bool]] = None):
    def ok(i: int, j: int) -> bool:
        mi, mj = str(items[i]["material"]), str(items[j]["material"])
        if mi == mj:
            return False
        return endpoint_ok is None or endpoint_ok(mi, mj)

    return ok


def _build_block(
    items: Sequence[Dict[str, Any]],
    idxs: Sequence[int],
    *,
    split_name: str,
    subset: str,
    same_image: bool,
    limit: int,
    fold: int,
    seed: int,
    per_budget: int,
    category_key: Optional[Callable[[int], object]] = None,
    endpoint_ok: Optional[Callable[[str, str], bool]] = None,
    test_kind: str = "na",
) -> List[Dict[str, Any]]:
    """Build one balanced same/diff block (either same-image or cross-image).

    ``category_key`` restricts pairing to items that share the key (S3 uses
    ``lvis_category``); ``None`` means no category constraint.
    """
    if len(idxs) < 2:
        return []
    rng = _group_rng(split_name, subset, test_kind, "SI" if same_image else "CI", seed=seed)

    def _mat(i: int) -> object:
        return items[i]["material"]

    def _cat(i: int) -> object:
        return category_key(i) if category_key is not None else 0

    def _img(i: int) -> object:
        return items[i]["image_id"]

    def same_group(i: int) -> object:
        return (_img(i), _cat(i), _mat(i)) if same_image else (_cat(i), _mat(i))

    def diff_group(i: int) -> object:
        return (_img(i), _cat(i)) if same_image else _cat(i)

    loc = _same_image_diff_group(items) if same_image else _cross_image(items)
    same_accept = loc
    diff_accept = _and(loc, _diff_material(items, endpoint_ok))

    max_rounds = per_budget * 3 + 2
    same = _match(items, idxs, same_group, same_accept, per_budget, rng, max_rounds=max_rounds)
    diff = _match(items, idxs, diff_group, diff_accept, per_budget, rng, max_rounds=max_rounds)
    same, diff = _balance_and_cap(same, diff, limit, rng)
    return _emit(
        items, same, diff, split_name=split_name, subset=subset, test_kind=test_kind,
        same_image=same_image, fold=fold, rng=rng,
    )


def build_s1_paco_pairs(
    instances: Sequence[Dict[str, Any]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S1_LIMITS,
) -> List[Dict[str, Any]]:
    """S1 pairs: 70/10/20 image-hash split, all (available) materials seen.

    Produces a balanced cross-image block *and* a balanced same-image block per
    subset (both tagged via ``same_image``), so M5 can report S1-same-image and
    S1-cross-image separately.  Only common-8 materials participate.
    """
    items = [it for it in instances if it["material"] in set(MATERIALS_8)]
    per_budget = max(k_per_image // 2, 1)
    rows: List[Dict[str, Any]] = []
    for subset in ("train", "val", "test"):
        idxs = [i for i, it in enumerate(items) if paco_image_split(it["image_id"], seed) == subset]
        if len(idxs) < 2:
            continue
        rows.extend(_build_block(items, idxs, split_name="S1", subset=subset, same_image=False,
                                 limit=limits[subset], fold=-1, seed=seed, per_budget=per_budget))
        rows.extend(_build_block(items, idxs, split_name="S1", subset=subset, same_image=True,
                                 limit=limits[subset], fold=-1, seed=seed, per_budget=per_budget))
    return rows


def build_s2_fold_paco_pairs(
    instances: Sequence[Dict[str, Any]],
    fold: int,
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S2_LIMITS,
    test_kind_limit: int = S2_TEST_KIND_LIMIT,
) -> List[Dict[str, Any]]:
    """S2 pairs for one fold (cross-image).

    Both the ``train``/``val`` pairs and *all three* ``test`` kinds are built
    strictly within the image-hash bucket of their subset -- ``train``/``val``
    from ``split_s1 in {train, val}`` images, and every ``test`` kind
    (``unseen_unseen`` / ``seen_seen`` / ``seen_unseen``) from ``split_s1 ==
    test`` images only.  This matters for PACO because a photo holds **many**
    instances: a held-out-material instance sitting in a train/val-bucket image
    would otherwise leak that whole scene into ``test`` while the image's
    sibling seen-material instances are used in ``train``/``val`` pairs.
    Restricting each held-out endpoint to the test bucket makes the S2 test
    image set disjoint from the fold's train/val image set (invariant 6).

    ``train``/``val`` never touch a held-out material; ``test`` is split into
    ``unseen_unseen`` (both held out, balanced core), ``seen_seen`` (neither,
    balanced control) and ``seen_unseen`` (exactly one, negative-only
    diagnostic).  Because the core ``unseen_unseen`` set is now confined to the
    ~20% test bucket of the held-out materials, its size can fall below
    ``test_kind_limit`` -- it is balanced to whatever the bucket allows.
    """
    held = set(S2_FOLDS[fold])
    per_budget = max(k_per_image // 2, 1)
    split_name = f"S2_f{fold}"

    items = [it for it in instances if it["material"] in set(MATERIALS_8)]
    seen_items = [it for it in items if it["material"] not in held]
    unseen_items = [it for it in items if it["material"] in held]

    rows: List[Dict[str, Any]] = []

    for subset in ("train", "val"):
        idxs = [i for i, it in enumerate(seen_items) if paco_image_split(it["image_id"], seed) == subset]
        rows.extend(_build_block(seen_items, idxs, split_name=split_name, subset=subset, same_image=False,
                                 limit=limits[subset], fold=fold, seed=seed, per_budget=per_budget))

    seen_test_idx = [i for i, it in enumerate(seen_items) if paco_image_split(it["image_id"], seed) == "test"]
    unseen_test_idx = [i for i, it in enumerate(unseen_items) if paco_image_split(it["image_id"], seed) == "test"]

    rows.extend(_build_block(unseen_items, unseen_test_idx, split_name=split_name,
                             subset="test", same_image=False, limit=test_kind_limit, fold=fold, seed=seed,
                             per_budget=per_budget, test_kind="unseen_unseen"))

    rows.extend(_build_block(seen_items, seen_test_idx, split_name=split_name, subset="test", same_image=False,
                             limit=test_kind_limit, fold=fold, seed=seed, per_budget=per_budget,
                             test_kind="seen_seen"))

    bip = [seen_items[i] for i in seen_test_idx] + [unseen_items[i] for i in unseen_test_idx]
    if len(bip) >= 2:
        rng = _group_rng(split_name, "test", "seen_unseen", "CI", seed=seed)

        def _one_held(mi: str, mj: str) -> bool:
            return (mi in held) != (mj in held)

        loc = _cross_image(bip)
        diff_accept = _and(loc, _diff_material(bip, _one_held))
        diff = _match(bip, list(range(len(bip))), lambda i: 0, diff_accept, per_budget, rng,
                      max_rounds=per_budget * 3 + 2)
        if len(diff) > test_kind_limit:
            sel = np.sort(rng.choice(len(diff), size=test_kind_limit, replace=False))
            diff = [diff[t] for t in sel]
        rows.extend(_emit(bip, [], diff, split_name=split_name, subset="test", test_kind="seen_unseen",
                          same_image=False, fold=fold, rng=rng))
    return rows


def build_s3_paco_pairs(
    instances: Sequence[Dict[str, Any]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S3_LIMITS,
) -> List[Dict[str, Any]]:
    """S3 pairs (cross-image): both ends share ``lvis_category``; same/diff
    material balanced.  A category one-hot baseline is 0.5 by construction."""
    items = [it for it in instances if it["material"] in set(MATERIALS_8)]
    per_budget = max(k_per_image // 2, 1)
    rows: List[Dict[str, Any]] = []
    for subset in ("train", "val", "test"):
        idxs = [i for i, it in enumerate(items) if paco_image_split(it["image_id"], seed) == subset]
        rows.extend(_build_block(items, idxs, split_name="S3", subset=subset, same_image=False,
                                 limit=limits[subset], fold=-1, seed=seed, per_budget=per_budget,
                                 category_key=lambda i: items[i]["lvis_category"]))
    return rows


def build_all_paco_pairs(
    instances: Sequence[Dict[str, Any]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
) -> List[Dict[str, Any]]:
    """Build S1 + S2 (4 folds) + S3 PACO pair rows for the instance table."""
    rows: List[Dict[str, Any]] = []
    rows.extend(build_s1_paco_pairs(instances, seed=seed, k_per_image=k_per_image))
    for fold in range(len(S2_FOLDS)):
        rows.extend(build_s2_fold_paco_pairs(instances, fold, seed=seed, k_per_image=k_per_image))
    rows.extend(build_s3_paco_pairs(instances, seed=seed, k_per_image=k_per_image))
    return rows


def instance_fold_s2(material: Optional[str]) -> Optional[int]:
    """S2 fold in which ``material`` (a common-8 name) is held out, else ``None``."""
    if material is None:
        return None
    return material_fold(material)
