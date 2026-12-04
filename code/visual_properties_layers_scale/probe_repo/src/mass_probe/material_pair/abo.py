"""ABO material-pair instance construction (plan M1 steps a-f).

The pipeline, all deterministic (seed ``20260909``):

a. **Census** -- ``parse_material_full`` (from ``my_code.labels``) over every ABO
   listing; keep the ones whose ``main_image`` exists and whose material maps to
   one coarse class; de-duplicate by ``image_id`` (material = per-image mode, ties
   dropped).
b. **Select** -- eight materials, capped at 60 images per (material, product_type)
   and ~500 per material (all of the scarce ``glass`` / ``rubber_foam``),
   round-robin over product types for diversity, reuse-first within each type.
c. **Segment** -- reuse an existing ``mask.png`` (mass136 / mass_material /
   masks/final) when one exists for the ``image_id``; otherwise SAM3 text-prompt
   segmentation, then a white-background flood-fill fallback.  QC keeps
   ``fg in [0.02, 0.90]`` with a single dominant connected component.
d. **Manifest** -- one row per *qualified* instance, with the S1 hash-split and
   the S2 held-out fold tag; a per-material x product-type ``_summary.json``.
e. Pairing lives in :mod:`mass_probe.material_pair.pairs`.
f. **Audit** -- 16 orig+mask overlays per material.

This module imports neither torch nor SAM3; the caller injects a ``segmenter``
object exposing ``segment(image_rgb, prompt) -> list[{"mask", "score"}]``.  The
``my_code`` helpers are imported lazily inside :func:`census` /
:func:`build_reuse_index` so the module (and its pairing sibling) import cleanly
without the ``my_code`` tree or OpenCV on the path.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mass_probe.material_pair.pairs import MATERIALS_8, image_split, material_fold

SEED: int = 20260909
DERIVED_ROOT: str = str(Path(os.getenv("ABO_DERIVED_ROOT", "data/ABO_derived")) / "material_pair")

PT_CAP: int = 60
PER_MATERIAL_DEFAULT: int = 500
TAKE_ALL: Tuple[str, ...] = ("glass", "rubber_foam")

FG_MIN: float = 0.02
FG_MAX: float = 0.90
CC_MIN: float = 0.50
SAM_SCORE_MIN: float = 0.50

TARGETS: Dict[str, int] = {
    "wood": 250, "metal": 250, "ceramic_stone": 250, "leather": 250,
    "fabric_textile": 250, "plastic": 250, "glass": 150, "rubber_foam": 120,
}
TOPUP_CAP: Dict[str, int] = {"glass": 60, "plastic": 60, "rubber_foam": 60}
TOPUP_POOL: int = 110

PHONE_CASE_PT: str = "CELLULAR_PHONE_CASE"


def census(paths: Any = None) -> "Any":
    """Return a DataFrame of resolved ABO candidates (one row per image_id).

    Columns: ``image_id, material, product_type, item_id, material_raw,
    src_rel_path``.  Includes every material (and phone cases); selection filters
    later.  Material is the per-image mode over that image's listings; images
    whose top-two materials tie are dropped.
    """
    import pandas as pd

    from my_code import io_utils
    from my_code.config import PathsConfig
    from my_code.labels import parse_material_full

    if paths is None:
        paths = PathsConfig()

    idx = io_utils.load_images_index(paths.images_csv())
    id2path = dict(zip(idx["image_id"], idx["path"]))

    per_image_mats: Dict[str, List[str]] = defaultdict(list)
    per_image_meta: Dict[str, Tuple[str, str, str]] = {}
    for rec in io_utils.iter_listings(paths.listings_dir()):
        iid = io_utils.get_main_image_id(rec)
        if not iid or iid not in id2path:
            continue
        mr = parse_material_full(rec)
        if not mr.has_material or mr.material_label is None:
            continue
        pt = io_utils.get_field_value(rec, "product_type") or ""
        item_id = io_utils.get_item_id(rec) or ""
        raw = ";".join(mr.material_raw_list)[:200]
        per_image_mats[iid].append(mr.material_label)
        per_image_meta.setdefault(iid, (str(pt), str(item_id), raw))

    rows: List[Dict[str, Any]] = []
    n_conflict = 0
    for iid, mats in per_image_mats.items():
        counts = Counter(mats).most_common()
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            n_conflict += 1
            continue
        pt, item_id, raw = per_image_meta[iid]
        rows.append({
            "image_id": iid,
            "material": counts[0][0],
            "product_type": pt,
            "item_id": item_id,
            "material_raw": raw,
            "src_rel_path": id2path[iid],
        })
    df = pd.DataFrame(rows).sort_values("image_id", kind="stable").reset_index(drop=True)
    df.attrs["n_conflict_dropped"] = n_conflict
    return df


def build_reuse_index(paths: Any = None) -> Dict[str, Tuple[str, str]]:
    """Map ``image_id -> (mask_png_path, source)`` over all pre-existing masks.

    Sources, in priority order: ``mass_material`` (703 material-labelled masks),
    ``mass136`` (2145 masks), ``masks_final`` (300 flood-fill/rembg/SAM masks).
    """
    import pandas as pd

    from my_code import io_utils
    from my_code.config import PathsConfig

    if paths is None:
        paths = PathsConfig()
    derived = Path(paths.derived_root)
    reuse: Dict[str, Tuple[str, str]] = {}

    mm_root = derived / "mass_material_dataset"
    mm_csv = mm_root / "manifest.csv"
    if mm_csv.is_file():
        mm = pd.read_csv(mm_csv)
        for iid, pt in zip(mm["image_id"].astype(str), mm["product_type"].astype(str)):
            mp = mm_root / pt / iid / "mask.png"
            if iid not in reuse and mp.is_file():
                reuse[iid] = (str(mp), "mass_material")

    m136_root = derived / "mass136_dataset"
    m136_csv = m136_root / "_manifest.csv"
    if m136_csv.is_file():
        m136 = pd.read_csv(m136_csv)
        for iid, cat in zip(m136["image_id"].astype(str), m136["category"].astype(str)):
            mp = m136_root / cat / iid / "mask.png"
            if iid not in reuse and mp.is_file():
                reuse[iid] = (str(mp), "mass136")

    final_root = derived / "masks" / "final"
    if final_root.is_dir():
        idx = io_utils.load_images_index(paths.images_csv())
        stem2id = {str(Path(p).with_suffix("")): str(i) for i, p in zip(idx["image_id"], idx["path"])}
        for mask_png in final_root.glob("*/*.png"):
            stem = f"{mask_png.parent.name}/{mask_png.stem}"
            iid = stem2id.get(stem)
            if iid and iid not in reuse:
                reuse[iid] = (str(mask_png), "masks_final")
    return reuse


def _stable_hash(*parts: object, seed: int = SEED) -> int:
    import hashlib

    key = ":".join([str(seed), *(str(p) for p in parts)])
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)


def select_candidates(
    cand_df: "Any",
    reuse_ids: Sequence[str],
    *,
    seed: int = SEED,
    pt_cap: int = PT_CAP,
    per_material: int = PER_MATERIAL_DEFAULT,
) -> "Any":
    """Select the images to segment (plan M1 step b) + the phone-case top-up pool.

    Returns a DataFrame with the census columns plus ``is_topup`` (bool).  Main
    rows are non-phone-case images of the eight materials; top-up rows are
    phone-case images of ``glass`` / ``plastic`` / ``rubber_foam`` (used later
    only if a material misses its target).  Within each product type, images that
    already have a reusable mask are preferred; product types are visited
    round-robin so the selection spans as many types as possible.
    """
    import pandas as pd

    reuse = set(map(str, reuse_ids))
    mats = set(MATERIALS_8)

    def _order_key(mat: str, pt: str, iid: str) -> Tuple[int, int]:
        return (0 if iid in reuse else 1, _stable_hash(mat, pt, iid, seed=seed))

    selected: List[Dict[str, Any]] = []

    main = cand_df[(cand_df["product_type"] != PHONE_CASE_PT) & (cand_df["material"].isin(mats))]
    by_mat_pt: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in main.to_dict("records"):
        by_mat_pt[r["material"]][r["product_type"]].append(r)

    for mat in MATERIALS_8:
        target = 10**9 if mat in TAKE_ALL else per_material
        pt_lists: Dict[str, List[Dict[str, Any]]] = {}
        for pt, recs in by_mat_pt[mat].items():
            recs_sorted = sorted(recs, key=lambda r: _order_key(mat, pt, r["image_id"]))
            pt_lists[pt] = recs_sorted[:pt_cap]
        pt_order = sorted(pt_lists, key=lambda p: (-len(pt_lists[p]), p))
        ptr = {p: 0 for p in pt_order}
        taken = 0
        while taken < target:
            progressed = False
            for p in pt_order:
                if taken >= target:
                    break
                if ptr[p] < len(pt_lists[p]):
                    rec = dict(pt_lists[p][ptr[p]])
                    rec["is_topup"] = False
                    selected.append(rec)
                    ptr[p] += 1
                    taken += 1
                    progressed = True
            if not progressed:
                break

    pc = cand_df[(cand_df["product_type"] == PHONE_CASE_PT) & (cand_df["material"].isin(TOPUP_CAP))]
    by_mat_pc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pc.to_dict("records"):
        by_mat_pc[r["material"]].append(r)
    for mat, recs in by_mat_pc.items():
        recs_sorted = sorted(recs, key=lambda r: _order_key(mat, PHONE_CASE_PT, r["image_id"]))
        for rec in recs_sorted[:TOPUP_POOL]:
            rec = dict(rec)
            rec["is_topup"] = True
            selected.append(rec)

    sel = pd.DataFrame(selected).drop_duplicates("image_id", keep="first").reset_index(drop=True)
    return sel


@dataclass
class MaskQC:
    fg_ratio: float
    largest_cc_ratio: float

    def qualifies(self, sam_score: Optional[float]) -> bool:
        if not (FG_MIN <= self.fg_ratio <= FG_MAX):
            return False
        if self.largest_cc_ratio < CC_MIN:
            return False
        if sam_score is not None and not np.isnan(sam_score) and sam_score < SAM_SCORE_MIN:
            return False
        return True


def mask_qc(mask_bin: np.ndarray) -> MaskQC:
    """Foreground ratio and dominant-connected-component fraction of a mask."""
    import cv2

    m = (np.asarray(mask_bin) > 0).astype(np.uint8)
    fg = float(m.mean())
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return MaskQC(fg, 0.0)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    return MaskQC(fg, float(areas.max() / total) if total > 0 else 0.0)


def _floodfill_mask(image_rgb: np.ndarray) -> Optional[np.ndarray]:
    """White-background flood-fill fallback (my_code tier A); ``None`` on failure."""
    try:
        from my_code.bg_detect import detect_white_background
        from my_code.mask_tier_a import mask_from_threshold_floodfill

        bg = detect_white_background(image_rgb)
        fg = mask_from_threshold_floodfill(image_rgb, bg)
        return (np.asarray(fg) > 0.5).astype(np.uint8)
    except Exception:
        return None


def process_image(
    rec: Dict[str, Any],
    out_dir: Path,
    reuse: Dict[str, Tuple[str, str]],
    *,
    segmenter: Any = None,
    prompt_fn: Any = None,
    abo_images_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Produce ``<out_dir>/<image_id>/{orig.jpg, mask.png, meta.json}`` for one
    image and return its meta row.  Idempotent: an existing ``meta.json`` is
    returned unchanged (segmentation resume)."""
    import cv2

    from my_code import io_utils
    from my_code.config import PathsConfig

    iid = str(rec["image_id"])
    item_dir = out_dir / iid
    meta_path = item_dir / "meta.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text())
        except Exception:
            pass
    item_dir.mkdir(parents=True, exist_ok=True)

    paths = PathsConfig()
    src = (abo_images_dir or paths.images_dir()) / rec["src_rel_path"]
    meta: Dict[str, Any] = {
        "image_id": iid, "item_id": rec.get("item_id", ""),
        "product_type": rec.get("product_type", ""), "material": rec["material"],
        "material_raw": rec.get("material_raw", ""), "is_topup": bool(rec.get("is_topup", False)),
        "src_rel_path": rec["src_rel_path"], "mask_source": None, "sam_score": float("nan"),
        "fg_ratio": float("nan"), "largest_cc_ratio": float("nan"), "prompt": None,
        "qualified": False, "status": "init",
    }

    image = io_utils.read_image_rgb(src)
    if image is None:
        meta["status"] = "read_fail"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False))
        return meta
    h, w = image.shape[:2]

    ext = Path(rec["src_rel_path"]).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        try:
            shutil.copyfile(src, item_dir / "orig.jpg")
        except Exception:
            cv2.imwrite(str(item_dir / "orig.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 100])
    else:
        cv2.imwrite(str(item_dir / "orig.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 100])

    mask: Optional[np.ndarray] = None
    source: Optional[str] = None
    sam_score = float("nan")
    prompt = None

    if iid in reuse:
        mp, msrc = reuse[iid]
        rm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if rm is not None:
            if rm.shape[:2] != (h, w):
                rm = cv2.resize(rm, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (rm > 127).astype(np.uint8)
            source = f"reuse_{msrc}"

    if mask is None and segmenter is not None:
        prompt = prompt_fn(rec) if prompt_fn else rec.get("product_type", "")
        try:
            insts = segmenter.segment(image, prompt)
        except Exception as exc:
            insts = []
            meta["status"] = f"seg_error:{type(exc).__name__}"
        if insts:
            best = max(insts, key=lambda d: d["score"])
            mask = (np.asarray(best["mask"]) > 0.5).astype(np.uint8)
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            sam_score = float(best["score"])
            source = "sam3"

    if mask is None:
        ff = _floodfill_mask(image)
        if ff is not None:
            mask = ff
            source = "floodfill"

    if mask is None:
        meta["status"] = meta["status"] if meta["status"].startswith("seg_error") else "no_mask"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False))
        return meta

    qc = mask_qc(mask)
    cv2.imwrite(str(item_dir / "mask.png"), mask * 255)
    meta.update({
        "mask_source": source, "sam_score": sam_score, "prompt": prompt,
        "fg_ratio": round(qc.fg_ratio, 6), "largest_cc_ratio": round(qc.largest_cc_ratio, 6),
        "qualified": bool(qc.qualifies(sam_score)), "status": "ok",
    })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False))
    return meta


def build_manifest(metas: Sequence[Dict[str, Any]], *, seed: int = SEED) -> "Any":
    """Assemble the qualified-instance manifest (plan M1 step d).

    Non-phone-case qualified images of the eight materials are all kept; qualified
    phone-case top-up images are added only up to each material's remaining need
    (target - non-topup qualified), capped by :data:`TOPUP_CAP`.  Adds
    ``split_s1`` (70/10/20 image hash) and ``fold_s2`` (the fold holding that
    material out).
    """
    import pandas as pd

    mats = set(MATERIALS_8)
    ok = [m for m in metas if m.get("qualified") and m.get("material") in mats]
    main = [m for m in ok if not m.get("is_topup")]
    topup = [m for m in ok if m.get("is_topup")]

    n_main = Counter(m["material"] for m in main)
    keep: List[Dict[str, Any]] = list(main)

    topup_by_mat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in topup:
        topup_by_mat[m["material"]].append(m)
    for mat, lst in topup_by_mat.items():
        lst.sort(key=lambda m: _stable_hash(mat, PHONE_CASE_PT, m["image_id"], seed=seed))
        need = min(TOPUP_CAP.get(mat, 0), max(0, TARGETS.get(mat, 0) - n_main.get(mat, 0)))
        keep.extend(lst[:need])

    rows: List[Dict[str, Any]] = []
    for m in keep:
        iid = str(m["image_id"])
        rows.append({
            "image_id": iid,
            "item_id": m.get("item_id", ""),
            "product_type": m.get("product_type", ""),
            "material": m["material"],
            "material_raw": m.get("material_raw", ""),
            "mask_source": m.get("mask_source"),
            "sam_score": m.get("sam_score", float("nan")),
            "fg_ratio": m.get("fg_ratio", float("nan")),
            "largest_cc_ratio": m.get("largest_cc_ratio", float("nan")),
            "is_topup": bool(m.get("is_topup", False)),
            "split_s1": image_split(iid, seed),
            "fold_s2": material_fold(m["material"]),
        })
    df = pd.DataFrame(rows).sort_values(["material", "image_id"], kind="stable").reset_index(drop=True)
    return df


def summarize(manifest_df: "Any", metas: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-material x product-type counts, mask-source distribution, pass rates."""
    df = manifest_df
    mat_pt: Dict[str, Dict[str, int]] = defaultdict(dict)
    for (mat, pt), g in df.groupby(["material", "product_type"]):
        mat_pt[mat][pt] = int(len(g))

    per_material = {}
    for mat in MATERIALS_8:
        sub = df[df["material"] == mat]
        per_material[mat] = {
            "n_qualified": int(len(sub)),
            "n_product_types": int(sub["product_type"].nunique()),
            "n_topup": int(sub["is_topup"].sum()) if len(sub) else 0,
            "target": TARGETS.get(mat),
            "meets_target": bool(len(sub) >= TARGETS.get(mat, 0)),
            "mask_source": {k: int(v) for k, v in Counter(sub["mask_source"]).items()},
            "split_s1": {k: int(v) for k, v in Counter(sub["split_s1"]).items()},
        }

    attempted = [m for m in metas if m.get("material") in set(MATERIALS_8)]
    src_pass = defaultdict(lambda: [0, 0])
    for m in attempted:
        src = m.get("mask_source") or "none"
        src_pass[src][1] += 1
        if m.get("qualified"):
            src_pass[src][0] += 1

    return {
        "n_manifest": int(len(df)),
        "n_attempted": int(len(attempted)),
        "materials": per_material,
        "material_x_product_type": {k: dict(sorted(v.items())) for k, v in sorted(mat_pt.items())},
        "mask_source_pass": {k: {"qualified": v[0], "attempted": v[1]} for k, v in sorted(src_pass.items())},
        "seed": SEED,
    }


def make_audit_collage(
    manifest_df: "Any", out_dir: Path, material: str, *, n: int = 16, seed: int = SEED, cell: int = 224
) -> Optional[Path]:
    """A grid of ``n`` random orig images with their mask edge/tint overlaid."""
    import cv2

    sub = manifest_df[manifest_df["material"] == material]
    if len(sub) == 0:
        return None
    rng = np.random.default_rng(_stable_hash("audit", material, seed=seed) % (2**31))
    idx = rng.permutation(len(sub))[:n]
    picks = sub.iloc[idx]

    cols = 4
    rows = int(np.ceil(len(picks) / cols))
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for k, (_, r) in enumerate(picks.iterrows()):
        d = out_dir / str(r["image_id"])
        img = cv2.imread(str(d / "orig.jpg"))
        msk = cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue
        img = cv2.resize(img, (cell, cell))
        msk = cv2.resize(msk, (cell, cell), interpolation=cv2.INTER_NEAREST)
        overlay = img.copy()
        overlay[msk > 127] = (0.5 * overlay[msk > 127] + np.array([0, 0, 128])).astype(np.uint8)
        cont, _ = cv2.findContours((msk > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cont, -1, (0, 255, 0), 2)
        rr, cc = divmod(k, cols)
        canvas[rr * cell:(rr + 1) * cell, cc * cell:(cc + 1) * cell] = overlay
    out_path = out_dir.parent / "abo_build" / f"audit_{material}.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path
