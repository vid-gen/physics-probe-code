"""Cross-image pair construction for the material-pair probe (plan M1 step e).

Where :mod:`mass_probe.pair_compare.pairs` builds pairs *inside one image*
(two masks of the same photo), the material-pair study pairs objects *across
images*: every ABO product photo is one object, and a pair joins two different
photos.  The seed / hash-split conventions are reused verbatim -- the split is a
pure SHA-256 function of ``image_id`` (imported :func:`image_split_bucket`), and
a seeded fair coin fixes the ``(a, b)`` order so ``a`` is never systematically
the "same" or lower-material object.

Four invariants are guaranteed **here**, not left to chance, and are checked by
``tests/test_material_pair_pairs.py``:

1. **No split leakage.**  Both members of every pair are in the same
   ``split``/``subset``; the split is a function of ``image_id`` alone, so a
   given image is only ever in one of train / val / test.
2. **Same/diff balance 1:1 (+/-1).**  For every balanceable group -- S1, S3 and
   the S2 ``train``/``val`` and the ``seen_seen`` / ``unseen_unseen`` test kinds
   -- the number of same-material (``label 1``) and different-material
   (``label 0``) pairs is equal to within one.
3. **S3 is category-controlled.**  Every S3 pair has
   ``product_type_a == product_type_b``; a product-type one-hot baseline is thus
   ``|Delta| = 0`` and cannot beat chance (plan H4).
4. **S2 holds materials out correctly.**  For fold ``f``, no ``train``/``val``
   pair touches either held-out material; ``test`` pairs are tagged
   ``unseen_unseen`` (both ends held out -- the core H3 metric), ``seen_seen``
   (neither) or ``seen_unseen`` (exactly one).

Design note on ``seen_unseen`` (documented, not silent): a *seen* material can
never equal an *unseen* one, so every ``seen_unseen`` pair is
different-material (``label 0``).  It is therefore a **negative-only** auxiliary
diagnostic (the false-positive rate on novel-vs-known pairs), *not* a balanced
bacc set; the balance invariant (2) deliberately excludes it, and it is reported
separately from the balanced ``unseen_unseen`` core of H3.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mass_probe.pair_compare.pairs import image_split_bucket

PAIR_SEED: int = 20260909
SPLIT_BUCKETS: Tuple[int, int] = (70, 80)
K_PER_IMAGE: int = 10

MATERIALS_8: Tuple[str, ...] = (
    "ceramic_stone",
    "fabric_textile",
    "glass",
    "leather",
    "metal",
    "plastic",
    "rubber_foam",
    "wood",
)
S2_FOLDS: Tuple[Tuple[str, str], ...] = tuple(
    (MATERIALS_8[2 * f], MATERIALS_8[2 * f + 1]) for f in range(4)
)

S1_LIMITS: Dict[str, int] = {"train": 30000, "val": 5000, "test": 10000}
S2_LIMITS: Dict[str, int] = {"train": 20000, "val": 4000, "test": 12000}
S2_TEST_KIND_LIMIT: int = 4000
S3_LIMITS: Dict[str, int] = {"train": 20000, "val": 4000, "test": 10000}

PAIR_COLUMNS: Tuple[str, ...] = (
    "split_name",
    "subset",
    "test_kind",
    "image_id_a",
    "image_id_b",
    "material_a",
    "material_b",
    "product_type_a",
    "product_type_b",
    "label",
    "seed_order",
    "pair_id",
)

__all__ = [
    "K_PER_IMAGE",
    "MATERIALS_8",
    "PAIR_COLUMNS",
    "PAIR_SEED",
    "S1_LIMITS",
    "S2_FOLDS",
    "S2_LIMITS",
    "S3_LIMITS",
    "SPLIT_BUCKETS",
    "build_all_pairs",
    "build_s1_pairs",
    "build_s2_fold_pairs",
    "build_s3_pairs",
    "image_split",
    "material_fold",
]


def image_split(image_id: str, seed: int = PAIR_SEED, buckets: Tuple[int, int] = SPLIT_BUCKETS) -> str:
    """Map ``image_id`` to ``train`` / ``val`` / ``test`` (70/10/20 hash split).

    Reuses :func:`mass_probe.pair_compare.pairs.image_split_bucket` -- the SHA-256
    of ``f"{seed}:{image_id}"`` mod 100 -- so the split is identical across
    processes and never depends on Python's salted ``hash()``.
    """
    train_max, val_max = buckets
    bucket = image_split_bucket(image_id, seed)
    if bucket < train_max:
        return "train"
    if bucket < val_max:
        return "val"
    return "test"


def material_fold(material: str) -> Optional[int]:
    """Return the S2 fold index (0..3) in which ``material`` is held out.

    ``None`` for materials outside :data:`MATERIALS_8` (e.g. ``paper`` /
    ``synthetic`` add-on classes, which never enter an S2 fold).
    """
    for f, held in enumerate(S2_FOLDS):
        if material in held:
            return f
    return None


def _group_rng(*parts: object, seed: int = PAIR_SEED) -> np.random.Generator:
    """A stable ``np.random.Generator`` keyed by the group identity."""
    import hashlib

    key = ":".join([str(seed), *(str(p) for p in parts)])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return np.random.default_rng(int(digest, 16))


def _gen_same(
    items: Sequence[Dict[str, object]],
    subgroup_key: Callable[[Dict[str, object]], object],
    per_budget: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """Same-material pairs: two items sharing ``subgroup_key`` (material, or
    (product_type, material) for S3).  Random matching capped at ``per_budget``
    appearances per item; unordered pairs are de-duplicated."""
    groups: Dict[object, List[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        groups[subgroup_key(it)].append(idx)

    budget = [per_budget] * len(items)
    seen: set = set()
    pairs: List[Tuple[int, int]] = []
    for _ in range(per_budget * 2 + 1):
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


def _gen_diff(
    items: Sequence[Dict[str, object]],
    group_key: Callable[[Dict[str, object]], object],
    per_budget: int,
    rng: np.random.Generator,
    endpoint_ok: Optional[Callable[[str, str], bool]] = None,
) -> List[Tuple[int, int]]:
    """Different-material pairs within each ``group_key`` group (all items share
    the key -- ``None`` for S1/S2, ``product_type`` for S3).  ``endpoint_ok``
    optionally restricts which (material_a, material_b) combinations are allowed
    (e.g. both held-out for ``unseen_unseen``)."""
    groups: Dict[object, List[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        groups[group_key(it)].append(idx)

    budget = [per_budget] * len(items)
    seen: set = set()
    pairs: List[Tuple[int, int]] = []
    for _ in range(per_budget * 3 + 1):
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
                mi, mj = str(items[i]["material"]), str(items[j]["material"])
                if mi == mj:
                    continue
                if endpoint_ok is not None and not endpoint_ok(mi, mj):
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
    """Subsample to an equal number of same / diff pairs, total <= ``limit``."""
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
    items: Sequence[Dict[str, object]],
    same: List[Tuple[int, int]],
    diff: List[Tuple[int, int]],
    *,
    split_name: str,
    subset: str,
    test_kind: str,
    rng: np.random.Generator,
) -> List[Dict[str, object]]:
    """Turn (i, j) index pairs into fully-tagged rows with a seeded a/b coin."""
    rows: List[Dict[str, object]] = []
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
                    "image_id_a": a["image_id"],
                    "image_id_b": b["image_id"],
                    "material_a": a["material"],
                    "material_b": b["material"],
                    "product_type_a": a["product_type"],
                    "product_type_b": b["product_type"],
                    "label": label,
                    "seed_order": swap,
                    "pair_id": f"{split_name}:{subset}:{test_kind}:{a['image_id']}#{b['image_id']}",
                }
            )
    return rows


def build_s1_pairs(
    instances: Sequence[Dict[str, object]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S1_LIMITS,
) -> List[Dict[str, object]]:
    """S1 pairs (plan 1.4): 70/10/20 image-hash split, all 8 materials seen.

    ``instances`` is one row per qualified image with keys ``image_id``,
    ``material`` and ``product_type``.
    """
    half = k_per_image // 2
    rows: List[Dict[str, object]] = []
    for subset in ("train", "val", "test"):
        pool = [it for it in instances if image_split(str(it["image_id"]), seed) == subset]
        if len(pool) < 2:
            continue
        rng = _group_rng("S1", subset, seed=seed)
        same = _gen_same(pool, lambda it: it["material"], half, rng)
        diff = _gen_diff(pool, lambda it: 0, half, rng)
        same, diff = _balance_and_cap(same, diff, limits[subset], rng)
        rows.extend(_emit(pool, same, diff, split_name="S1", subset=subset, test_kind="na", rng=rng))
    return rows


def build_s2_fold_pairs(
    instances: Sequence[Dict[str, object]],
    fold: int,
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S2_LIMITS,
    test_kind_limit: int = S2_TEST_KIND_LIMIT,
) -> List[Dict[str, object]]:
    """S2 pairs for one fold (plan 1.4 S2).

    Seen (S) images are hash-split into ``train`` (<70) / ``val`` ([70,90)) /
    ``test`` ([90,100)); held-out (U) images are used only in ``test``.  This
    guarantees invariant 4: ``train``/``val`` pairs never touch a held-out
    material, and no image appears in both ``train``/``val`` and ``test``.
    """
    held = set(S2_FOLDS[fold])
    half = k_per_image // 2
    split_name = f"S2_f{fold}"

    fold_items = [it for it in instances if it["material"] in set(MATERIALS_8)]
    seen_items = [it for it in fold_items if it["material"] not in held]
    unseen_items = [it for it in fold_items if it["material"] in held]

    def _seen_subset(subset: str) -> List[Dict[str, object]]:
        return [it for it in seen_items if image_split(str(it["image_id"]), seed) == subset]

    rows: List[Dict[str, object]] = []

    for subset in ("train", "val"):
        pool = _seen_subset(subset)
        if len(pool) < 2:
            continue
        rng = _group_rng(split_name, subset, seed=seed)
        same = _gen_same(pool, lambda it: it["material"], half, rng)
        diff = _gen_diff(pool, lambda it: 0, half, rng)
        same, diff = _balance_and_cap(same, diff, limits[subset], rng)
        rows.extend(_emit(pool, same, diff, split_name=split_name, subset=subset, test_kind="na", rng=rng))

    seen_test = _seen_subset("test")

    if len(unseen_items) >= 2:
        rng = _group_rng(split_name, "test", "unseen_unseen", seed=seed)
        same = _gen_same(unseen_items, lambda it: it["material"], half, rng)
        diff = _gen_diff(unseen_items, lambda it: 0, half, rng)
        same, diff = _balance_and_cap(same, diff, test_kind_limit, rng)
        rows.extend(
            _emit(unseen_items, same, diff, split_name=split_name, subset="test", test_kind="unseen_unseen", rng=rng)
        )

    if len(seen_test) >= 2:
        rng = _group_rng(split_name, "test", "seen_seen", seed=seed)
        same = _gen_same(seen_test, lambda it: it["material"], half, rng)
        diff = _gen_diff(seen_test, lambda it: 0, half, rng)
        same, diff = _balance_and_cap(same, diff, test_kind_limit, rng)
        rows.extend(
            _emit(seen_test, same, diff, split_name=split_name, subset="test", test_kind="seen_seen", rng=rng)
        )

    if seen_test and unseen_items:
        rng = _group_rng(split_name, "test", "seen_unseen", seed=seed)
        bip = list(seen_test) + list(unseen_items)
        n_seen = len(seen_test)

        def _one_held(mi: str, mj: str) -> bool:
            return (mi in held) != (mj in held)

        diff = _gen_diff(bip, lambda it: 0, min(half, k_per_image), rng, endpoint_ok=_one_held)
        if len(diff) > test_kind_limit:
            sel = np.sort(rng.choice(len(diff), size=test_kind_limit, replace=False))
            diff = [diff[t] for t in sel]
        rows.extend(
            _emit(bip, [], diff, split_name=split_name, subset="test", test_kind="seen_unseen", rng=rng)
        )
        _ = n_seen

    return rows


def build_s3_pairs(
    instances: Sequence[Dict[str, object]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
    limits: Dict[str, int] = S3_LIMITS,
) -> List[Dict[str, object]]:
    """S3 pairs (plan 1.4 / H4): both ends share ``product_type``; same/diff
    material balanced.  A product-type one-hot baseline is 0.5 by construction."""
    half = k_per_image // 2
    rows: List[Dict[str, object]] = []
    for subset in ("train", "val", "test"):
        pool = [it for it in instances if image_split(str(it["image_id"]), seed) == subset]
        if len(pool) < 2:
            continue
        rng = _group_rng("S3", subset, seed=seed)
        same = _gen_same(pool, lambda it: (it["product_type"], it["material"]), half, rng)
        diff = _gen_diff(pool, lambda it: it["product_type"], half, rng)
        same, diff = _balance_and_cap(same, diff, limits[subset], rng)
        rows.extend(_emit(pool, same, diff, split_name="S3", subset=subset, test_kind="na", rng=rng))
    return rows


def build_all_pairs(
    instances: Sequence[Dict[str, object]],
    *,
    seed: int = PAIR_SEED,
    k_per_image: int = K_PER_IMAGE,
) -> List[Dict[str, object]]:
    """Build S1 + S2 (4 folds) + S3 pair rows for the ABO instance table."""
    rows: List[Dict[str, object]] = []
    rows.extend(build_s1_pairs(instances, seed=seed, k_per_image=k_per_image))
    for fold in range(len(S2_FOLDS)):
        rows.extend(build_s2_fold_pairs(instances, fold, seed=seed, k_per_image=k_per_image))
    rows.extend(build_s3_pairs(instances, seed=seed, k_per_image=k_per_image))
    return rows
