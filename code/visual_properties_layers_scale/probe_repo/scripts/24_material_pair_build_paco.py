#!/usr/bin/env python
"""Build the PACO-LVIS material-pair dataset (plan M2 steps a-f).

Stages (each cached / resumable; ``--stage all`` runs them in order):

  inventory  a) read the 3 PACO json splits, inventory the material vocabulary,
                keep single-material + valid-segmentation instances, decode masks
                and apply the >=1024 px / >=4 patch filter -> full qualifying
                instance table + ``inventory.json`` (the [V2.1] count table).
  select     c) pick <= max_images images (prioritise same-image-pairable images
                and protect the scarce `leather` class) -> selected instances.
  download   c) fetch the selected images by ``coco_url`` (single-image wget,
                <=8 concurrency, 3 retries, failures logged).
  masks      d) decode + save each downloaded instance's mask PNG; finalise the
                instance manifest (only images actually on disk).
  pairs      e) S1 (same/cross image) + S2 (4 held-out folds) + S3
                (category-controlled) pair tables (material_pair/pairs_paco.py).
  audit      f) per-material 16-example collages + a same-image-pair collage.
  selfcheck     write the [V2.1]-[V2.5] SELF_CHECK count tables.

Run:
  PYTHONPATH=src python scripts/24_material_pair_build_paco.py --stage all \
      --config configs/experiments/material_pair_paco.yaml
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mass_probe.material_pair import paco
from mass_probe.material_pair.pairs_paco import (
    PAIR_COLUMNS,
    build_all_paco_pairs,
    instance_fold_s2,
    paco_image_split,
)

REPO = Path(__file__).resolve().parents[1]


def load_cfg(path: str) -> Dict[str, Any]:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)["paco"]


def _abspath(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (REPO / q)


def stage_inventory(cfg: Dict[str, Any], out_dir: Path, force: bool = False) -> pd.DataFrame:
    qual_path = out_dir / "_qualifying_instances.parquet"
    inv_path = out_dir / "inventory.json"
    if qual_path.exists() and inv_path.exists() and not force:
        print(f"[inventory] cache hit -> {qual_path}")
        return pd.read_parquet(qual_path)

    ann_dir = _abspath(cfg["annotations_dir"])
    mat_ids = set(cfg["material_attr_ids"])
    min_area = int(cfg["min_area_px"])
    min_np = int(cfg["min_n_patches_512"])

    mat_all: collections.Counter = collections.Counter()
    mat_qual: collections.Counter = collections.Counter()
    op_all: collections.Counter = collections.Counter()
    op_qual: collections.Counter = collections.Counter()
    seg_qual: collections.Counter = collections.Counter()
    n_single = n_multi = n_zero = 0
    n_seg_invalid = 0
    records: List[Dict[str, Any]] = []
    t0 = time.time()

    for sp in cfg["splits"]:
        with open(ann_dir / f"paco_lvis_v1_{sp}.json") as f:
            d = json.load(f)
        cats = {c["id"]: c["name"] for c in d["categories"]}
        imgs = {im["id"]: im for im in d["images"]}
        by_img: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
        for a in d["annotations"]:
            by_img[a["image_id"]].append(a)

        for iid, anns in by_img.items():
            im = imgs[iid]
            h, w, url = int(im["height"]), int(im["width"]), im["coco_url"]
            cand: List[Tuple[Dict[str, Any], str, Optional[str]]] = []
            for a in anns:
                aids = a.get("attribute_ids", [])
                nm = sum(1 for x in aids if x in mat_ids)
                if nm == 0:
                    n_zero += 1
                    continue
                if nm > 1:
                    n_multi += 1
                    continue
                n_single += 1
                raw, common = paco.material_of_attribute_ids(aids)
                mat_all[raw] += 1
                op_all["part" if paco.annotation_is_part(a) else "object"] += 1
                seg = a.get("segmentation")
                if not seg:
                    n_seg_invalid += 1
                    continue
                is_rle = isinstance(seg, dict)
                pre = (a["area"] >= min_area) if is_rle else True
                if pre:
                    cand.append((a, raw, common))

            if not cand:
                continue
            masks: List[np.ndarray] = []
            metas: List[Tuple[Dict[str, Any], str, Optional[str], str, int]] = []
            for a, raw, common in cand:
                try:
                    m, st = paco.decode_segmentation(a["segmentation"], h, w)
                except Exception:
                    n_seg_invalid += 1
                    continue
                if m.shape != (h, w):
                    continue
                da = int(m.sum())
                if da < min_area:
                    continue
                masks.append(m)
                metas.append((a, raw, common, st, da))
            if not masks:
                continue
            npatch = paco.n_patches_512_batch(np.stack(masks, 0))
            for (a, raw, common, st, da), npx, m in zip(metas, npatch, masks):
                if int(npx) < min_np:
                    continue
                is_part = paco.annotation_is_part(a)
                lvis = paco.lvis_category_of(cats[a["category_id"]])
                mat_qual[raw] += 1
                op_qual["part" if is_part else "object"] += 1
                seg_qual[st] += 1
                bbox = paco.mask_bbox_xywh(m)
                records.append(
                    {
                        "image_id": int(iid),
                        "ann_id": int(a["id"]),
                        "is_part": bool(is_part),
                        "obj_ann_id": int(a["obj_ann_id"]),
                        "parent_ann_id": int(a["obj_ann_id"]) if is_part else None,
                        "lvis_category": lvis,
                        "category_id": int(a["category_id"]),
                        "material_raw": raw,
                        "material": common,
                        "bbox_x": bbox[0], "bbox_y": bbox[1], "bbox_w": bbox[2], "bbox_h": bbox[3],
                        "area": da,
                        "n_patches": int(npx),
                        "seg_type": st,
                        "width": w, "height": h,
                        "coco_url": url,
                        "paco_split": sp,
                        "split_s1": paco_image_split(iid),
                        "fold_s2": instance_fold_s2(common),
                    }
                )
        del d, by_img, imgs, cats
        gc.collect()
        print(f"[inventory] {sp}: cum qualifying={len(records)} elapsed={time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(records)
    df.to_parquet(qual_path)

    common_qual: collections.Counter = collections.Counter()
    for raw, n in mat_qual.items():
        common_qual[str(paco.PACO_MATERIAL_TO_COMMON[raw])] += n
    common_single: collections.Counter = collections.Counter()
    for raw, n in mat_all.items():
        common_single[str(paco.PACO_MATERIAL_TO_COMMON[raw])] += n

    g = df.groupby("image_id")
    n_inst_per_img = g.size()
    n_groups_per_img = g["obj_ann_id"].nunique()

    inventory = {
        "annotation_material_multiplicity": {"single": n_single, "multi": n_multi, "zero": n_zero},
        "n_segmentation_invalid_dropped": n_seg_invalid,
        "attribute_types": ["color", "pattern_marking", "material", "transparency"],
        "material_vocabulary": paco.PACO_MATERIAL_NAMES,
        "material_map_raw_to_common": {k: v for k, v in paco.PACO_MATERIAL_TO_COMMON.items()},
        "material_raw_counts_single_prefilter": dict(mat_all),
        "material_raw_counts_qualifying": dict(mat_qual),
        "common_material_counts_single_prefilter": dict(common_single),
        "common_material_counts_qualifying": dict(common_qual),
        "object_part_all_single": dict(op_all),
        "object_part_qualifying": dict(op_qual),
        "seg_type_qualifying": dict(seg_qual),
        "total_qualifying_instances": int(len(df)),
        "unique_qualifying_images": int(df["image_id"].nunique()),
        "qualifying_instances_by_split_s1": df["split_s1"].value_counts().to_dict(),
        "images_ge2_qualifying_instances": int((n_inst_per_img >= 2).sum()),
        "images_ge2_distinct_object_groups_same_image_pairable": int((n_groups_per_img >= 2).sum()),
        "filter": {"min_area_px": min_area, "min_n_patches_512": min_np,
                   "drop_multi_material": True, "single_material_definition": "exactly one attr id in 41..54"},
        "seed": 20260909,
    }
    with open(inv_path, "w") as f:
        json.dump(inventory, f, indent=2, default=str)
    print(f"[inventory] wrote {inv_path} and {qual_path} ({len(df)} instances)")
    return df


def _order_key(image_id: int, n_groups: int, n_mats: int, seed: int) -> Tuple:
    h = hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()
    return (-n_groups, -n_mats, h)


def stage_select(cfg: Dict[str, Any], df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    max_images = int(cfg["max_images"])
    seed = int(cfg["select"]["seed"])
    protect = set(cfg["select"].get("protect_rare_materials", []))

    per_img = df.groupby("image_id")
    info = pd.DataFrame({
        "n_groups": per_img["obj_ann_id"].nunique(),
        "n_inst": per_img.size(),
        "n_common_mats": per_img["material"].nunique(),
    })
    mats_by_img = per_img["material"].agg(lambda s: set(x for x in s if x is not None))
    info["has_protected"] = mats_by_img.apply(lambda s: len(s & protect) > 0)
    info = info.reset_index()

    tier1 = info[info["has_protected"]].copy()
    tier2 = info[(info["n_groups"] >= 2) & (~info["has_protected"])].copy()
    tier3 = info[(info["n_groups"] < 2) & (~info["has_protected"])].copy()

    def _ordered(t: pd.DataFrame) -> List[int]:
        keys = [(_order_key(int(r.image_id), int(r.n_groups), int(r.n_common_mats), seed), int(r.image_id))
                for r in t.itertuples()]
        keys.sort()
        return [iid for _, iid in keys]

    chosen: List[int] = []
    for t in (tier1, tier2, tier3):
        if len(chosen) >= max_images:
            break
        for iid in _ordered(t):
            if len(chosen) >= max_images:
                break
            chosen.append(iid)
    chosen_set = set(chosen)
    sel = df[df["image_id"].isin(chosen_set)].copy()
    sel.to_parquet(out_dir / "_selected_instances.parquet")
    print(f"[select] tier1(protected)={len(tier1)} tier2(pairable)={len(tier2)} tier3={len(tier3)}")
    print(f"[select] selected images={len(chosen_set)} instances={len(sel)} "
          f"(cap {max_images})")
    return sel


def _download_one(url: str, dest: Path, retries: int, timeout_s: int) -> Tuple[bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, "cached"
    tmp = dest.with_suffix(".tmp")
    last = ""
    for attempt in range(retries):
        try:
            r = subprocess.run(
                ["wget", "-q", f"--timeout={timeout_s}", "--tries=1", "-O", str(tmp), url],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                from PIL import Image

                try:
                    with Image.open(tmp) as im:
                        im.verify()
                    tmp.rename(dest)
                    return True, "ok"
                except Exception as e:
                    last = f"corrupt:{e}"
                    tmp.unlink(missing_ok=True)
            else:
                last = f"wget_rc={r.returncode}"
                tmp.unlink(missing_ok=True)
        except Exception as e:
            last = f"exc:{e}"
            tmp.unlink(missing_ok=True)
        time.sleep(1.5 * (attempt + 1))
    return False, last


def stage_download(cfg: Dict[str, Any], sel: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    images_root = _abspath(cfg["images_root"])
    dl = cfg["download"]
    conc = int(dl["max_concurrency"])
    retries = int(dl["retries"])
    timeout_s = int(dl["timeout_s"])

    imgs = sel.drop_duplicates("image_id")[["image_id", "coco_url", "paco_split"]].to_dict("records")
    for sp in cfg["splits"]:
        (images_root / sp).mkdir(parents=True, exist_ok=True)

    def _task(rec: Dict[str, Any]) -> Tuple[int, bool, str, str]:
        sp = rec["paco_split"]
        dest = images_root / sp / paco.coco_filename(rec["image_id"])
        ok, msg = _download_one(rec["coco_url"], dest, retries, timeout_s)
        return int(rec["image_id"]), ok, msg, str(dest)

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(_task, r) for r in imgs]
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 500 == 0:
                ok = sum(1 for _, o, _, _ in results if o)
                print(f"[download] {done}/{len(imgs)} ok={ok} elapsed={time.time()-t0:.0f}s", flush=True)

    ok_ids = {iid for iid, o, _, _ in results if o}
    failures = [{"image_id": iid, "reason": msg} for iid, o, msg, _ in results if not o]
    with open(out_dir / "download_failures.json", "w") as f:
        json.dump({"n_requested": len(imgs), "n_ok": len(ok_ids), "n_failed": len(failures),
                   "failures": failures}, f, indent=2)
    path_map = {iid: dest for iid, o, _, dest in results if o}
    sel = sel[sel["image_id"].isin(ok_ids)].copy()
    sel["image_path"] = sel["image_id"].map(path_map)
    sel.to_parquet(out_dir / "_downloaded_instances.parquet")
    print(f"[download] requested={len(imgs)} ok={len(ok_ids)} failed={len(failures)} "
          f"instances_after={len(sel)}")
    return sel


def stage_masks(cfg: Dict[str, Any], sel: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ann_dir = _abspath(cfg["annotations_dir"])
    masks_root = _abspath(cfg["masks_root"])
    masks_root.mkdir(parents=True, exist_ok=True)

    want: Dict[str, Dict[int, int]] = collections.defaultdict(dict)
    for r in sel.itertuples():
        want[r.paco_split][int(r.ann_id)] = 1
    seg_by_ann: Dict[int, Tuple[Any, int, int]] = {}
    for sp in cfg["splits"]:
        if not want.get(sp):
            continue
        with open(ann_dir / f"paco_lvis_v1_{sp}.json") as f:
            d = json.load(f)
        imgs = {im["id"]: (int(im["height"]), int(im["width"])) for im in d["images"]}
        wanted = want[sp]
        for a in d["annotations"]:
            if a["id"] in wanted:
                h, w = imgs[a["image_id"]]
                seg_by_ann[int(a["id"])] = (a["segmentation"], h, w)
        del d, imgs
        gc.collect()

    mask_paths: Dict[int, str] = {}
    n_written = 0
    for r in sel.itertuples():
        ann_id = int(r.ann_id)
        seg, h, w = seg_by_ann[ann_id]
        m, _ = paco.decode_segmentation(seg, h, w)
        dest = masks_root / f"{int(r.image_id)}_{ann_id}.png"
        paco.save_mask_png(m, str(dest))
        mask_paths[ann_id] = str(dest)
        n_written += 1
    sel = sel.copy()
    sel["mask_path"] = sel["ann_id"].map(mask_paths)

    cols = ["image_id", "ann_id", "is_part", "obj_ann_id", "parent_ann_id", "lvis_category",
            "category_id", "material_raw", "material", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
            "area", "n_patches", "seg_type", "width", "height", "coco_url", "paco_split",
            "split_s1", "fold_s2", "image_path", "mask_path"]
    sel = sel[cols].sort_values(["image_id", "ann_id"], kind="stable").reset_index(drop=True)
    manifest_path = _abspath(cfg["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    sel.to_parquet(manifest_path)
    print(f"[masks] wrote {n_written} mask PNGs; manifest {manifest_path} rows={len(sel)}")
    return sel


def stage_pairs(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    instances = [
        {
            "ann_id": int(r.ann_id),
            "image_id": int(r.image_id),
            "obj_ann_id": int(r.obj_ann_id),
            "is_part": bool(r.is_part),
            "material": r.material,
            "material_raw": r.material_raw,
            "lvis_category": r.lvis_category,
        }
        for r in manifest.itertuples()
    ]
    rows = build_all_paco_pairs(instances)
    pairs = pd.DataFrame(rows, columns=list(PAIR_COLUMNS))
    pairs_path = _abspath(cfg["pairs_manifest"])
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(pairs_path)
    print(f"[pairs] wrote {pairs_path} rows={len(pairs)}")
    br = pairs.groupby(["split_name", "subset", "test_kind", "same_image"]).agg(
        n=("label", "size"), n_pos=("label", "sum")).reset_index()
    br.to_csv(out_dir / "pairs_breakdown.csv", index=False)
    print(br.to_string(index=False))
    return pairs


def _overlay(img: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.45) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = mask.astype(bool)
    for c in range(3):
        out[..., c][m] = (1 - alpha) * out[..., c][m] + alpha * color[c]
    return out.clip(0, 255).astype(np.uint8)


def _grid(tiles: List[np.ndarray], cols: int, tile: int = 224) -> np.ndarray:
    import cv2

    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        rt = cv2.resize(t, (tile, tile))
        canvas[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = rt
    return canvas


def stage_audit(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path) -> None:
    from PIL import Image

    seed = 20260909
    rng = np.random.default_rng(seed)
    common = [m for m in paco.COMMON_MATERIALS_8]

    def _load(r) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        try:
            img = np.array(Image.open(r["image_path"]).convert("RGB"))
            mask = (np.array(Image.open(r["mask_path"]).convert("L")) > 127).astype(np.uint8)
            if mask.shape != img.shape[:2]:
                return None
            return img, mask
        except Exception:
            return None

    for mat in common:
        sub = manifest[manifest["material"] == mat]
        if len(sub) == 0:
            continue
        idx = rng.choice(len(sub), size=min(16, len(sub)), replace=False)
        tiles = []
        for k in idx:
            r = sub.iloc[int(k)]
            lm = _load(r)
            if lm is None:
                continue
            img, mask = lm
            tiles.append(_overlay(img, mask))
        if tiles:
            out = _grid(tiles, cols=4)
            Image.fromarray(out).save(out_dir / f"audit_{mat}.jpg", quality=88)
    g = manifest.groupby("image_id")["obj_ann_id"].nunique()
    multi = list(g[g >= 2].index)
    rng.shuffle(multi)
    tiles = []
    for iid in multi[:8]:
        sub = manifest[manifest["image_id"] == iid]
        groups = sub.drop_duplicates("obj_ann_id")
        if len(groups) < 2:
            continue
        r0, r1 = groups.iloc[0], groups.iloc[1]
        lm0, lm1 = _load(r0), _load(r1)
        if lm0 is None or lm1 is None:
            continue
        img, m0 = lm0
        _, m1 = lm1
        ov = _overlay(_overlay(img, m0, (255, 0, 0)), m1, (0, 128, 255))
        tiles.append(ov)
    if tiles:
        Image.fromarray(_grid(tiles, cols=4, tile=256)).save(out_dir / "audit_same_image_pairs.jpg", quality=88)
    print(f"[audit] wrote per-material + same-image collages to {out_dir}")


def stage_selfcheck(cfg: Dict[str, Any], out_dir: Path) -> None:
    inv = json.load(open(out_dir / "inventory.json"))
    manifest = pd.read_parquet(_abspath(cfg["manifest"]))
    pairs = pd.read_parquet(_abspath(cfg["pairs_manifest"]))
    dlf = json.load(open(out_dir / "download_failures.json"))

    counts = {
        "V2.1_inventory": {
            "single_material_instances": inv["annotation_material_multiplicity"]["single"],
            "multi_material_dropped": inv["annotation_material_multiplicity"]["multi"],
            "zero_material": inv["annotation_material_multiplicity"]["zero"],
            "material_raw_qualifying": inv["material_raw_counts_qualifying"],
            "common_material_qualifying": inv["common_material_counts_qualifying"],
            "object_part_qualifying": inv["object_part_qualifying"],
            "total_qualifying_instances": inv["total_qualifying_instances"],
            "same_image_pairable_images": inv["images_ge2_distinct_object_groups_same_image_pairable"],
        },
        "V2.2_download": {
            "requested": dlf["n_requested"], "ok": dlf["n_ok"], "failed": dlf["n_failed"],
            "manifest_unique_images": int(manifest["image_id"].nunique()),
            "manifest_instances": int(len(manifest)),
        },
        "V2.3_pairs_per_group": pairs.groupby(["split_name", "subset", "test_kind", "same_image"])
        .agg(n=("label", "size"), n_pos=("label", "sum")).reset_index().to_dict("records"),
    }
    with open(out_dir / "selfcheck_counts.json", "w") as f:
        json.dump(counts, f, indent=2, default=str)
    print(f"[selfcheck] wrote {out_dir/'selfcheck_counts.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/material_pair_paco.yaml")
    ap.add_argument("--stage", default="all",
                    choices=["all", "inventory", "select", "download", "masks", "pairs", "audit", "selfcheck"])
    ap.add_argument("--force-inventory", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(str(_abspath(args.config)))
    out_dir = _abspath(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = ["inventory", "select", "download", "masks", "pairs", "audit", "selfcheck"] \
        if args.stage == "all" else [args.stage]

    df = None
    for st in stages:
        if st == "inventory":
            df = stage_inventory(cfg, out_dir, force=args.force_inventory)
        elif st == "select":
            df = df if df is not None else pd.read_parquet(out_dir / "_qualifying_instances.parquet")
            df = stage_select(cfg, df, out_dir)
        elif st == "download":
            df = df if df is not None else pd.read_parquet(out_dir / "_selected_instances.parquet")
            df = stage_download(cfg, df, out_dir)
        elif st == "masks":
            df = df if df is not None else pd.read_parquet(out_dir / "_downloaded_instances.parquet")
            df = stage_masks(cfg, df, out_dir)
        elif st == "pairs":
            man = pd.read_parquet(_abspath(cfg["manifest"]))
            stage_pairs(cfg, man, out_dir)
        elif st == "audit":
            man = pd.read_parquet(_abspath(cfg["manifest"]))
            stage_audit(cfg, man, out_dir)
        elif st == "selfcheck":
            stage_selfcheck(cfg, out_dir)


if __name__ == "__main__":
    main()
