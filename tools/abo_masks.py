"""Rebuild local ABO inputs using the paper's sample IDs and mask provenance."""
from pathlib import Path
from functools import lru_cache
import os
import tempfile

import numpy as np
import pandas as pd

from install_artifacts import safe_path
from my_code.bg_detect import detect_white_background
from my_code.build_mass136_dataset import build_prompt
from my_code.io_utils import read_image_rgb
from my_code.mask_tier_a import mask_from_threshold_floodfill
from my_code.postprocess import postprocess_mask
from my_code.prompt_map import get_prompt
from my_code.qc import compute_mask_qc
from my_code.sam3_segmenter import build_sam3, segment_by_text


def _floodfill(image, cleaned):
    raw = mask_from_threshold_floodfill(image, detect_white_background(image))
    if cleaned:
        mask = postprocess_mask(raw)
        if compute_mask_qc(mask, image).is_multi_object:
            mask = postprocess_mask(raw, keep_largest_k=0)
        return mask
    return raw


def _store(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(data)
        except BaseException:
            file.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _encode(ext, image, options=()):
    import cv2

    ok, buffer = cv2.imencode(ext, image, list(options))
    if not ok:
        raise ValueError(f"Could not encode {ext} image")
    return buffer.tobytes()


def rebuild(abo_root, manifest_dir, data_root, tasks, model_id, device, check_image_mask):
    import cv2

    abo_root = Path(abo_root).resolve()
    source_root = abo_root / "images" / "small"
    index_path = abo_root / "images" / "metadata" / "images.csv.gz"
    if not source_root.is_dir() or not index_path.is_file():
        raise ValueError("Expected images/small/ and images/metadata/images.csv.gz under --abo-root.")
    index = pd.read_csv(index_path, usecols=["image_id", "path"], dtype=str,
                        keep_default_na=False).set_index("image_id")["path"]
    if not index.index.is_unique:
        raise ValueError("Duplicate image IDs in the ABO image index")
    mass = pd.read_parquet(manifest_dir / "abo_mass136.parquet")
    mass_rows = {str(row.image_id): row for row in mass.itertuples(index=False)}

    @lru_cache(maxsize=1)
    def sam_model():
        return build_sam3(model_id, device=device)

    for task in tasks:
        rows = mass if task == "mass" else pd.read_parquet(manifest_dir / "material_pair_abo.parquet")
        print(f"Rebuilding ABO {task} inputs ({len(rows)} rows)", flush=True)
        for row in rows.itertuples(index=False):
            iid = str(row.image_id)
            if iid not in index:
                raise ValueError(f"ABO images index is missing image_id {iid}")
            original = safe_path(source_root, str(index.at[iid]))
            if not original.is_file():
                raise ValueError(f"Missing ABO source image for {iid}: {original}")
            mass_root = data_root / "mass136_dataset"
            if task == "mass":
                jpeg = safe_path(mass_root, row.rgb_path)
                mask_file = safe_path(mass_root, row.mask_path)
                route = "sam3"
            else:
                jpeg = safe_path(data_root / "material_pair", f"{iid}/orig.jpg")
                mask_file = safe_path(data_root / "material_pair", f"{iid}/mask.png")
                route = row.mask_source
            image = read_image_rgb(original)
            if image is None:
                raise ValueError(f"Unreadable ABO source image for {iid}: {original}")
            if original.suffix.lower() in {".jpg", ".jpeg"} or task == "mass":
                rgb_bytes = original.read_bytes()
            else:
                rgb_bytes = _encode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                    (cv2.IMWRITE_JPEG_QUALITY, 100))
            _store(jpeg, rgb_bytes)
            if mask_file.is_file():
                check_image_mask(jpeg, mask_file)
                continue
            if route in {"floodfill", "reuse_masks_final"}:
                mask = _floodfill(image, cleaned=(route == "reuse_masks_final"))
            else:
                category = str(row.product_type)
                if route == "reuse_mass136":
                    if iid not in mass_rows:
                        raise ValueError(f"Missing source mass manifest row for {iid}")
                    original_mass = mass_rows[iid]
                    category = str(original_mass.product_type)
                    existing = safe_path(mass_root, original_mass.mask_path)
                    if existing.is_file():
                        check_image_mask(jpeg, existing)
                        _store(mask_file, existing.read_bytes())
                        continue
                elif route not in {"sam3", "reuse_mass_material"}:
                    raise ValueError(f"Unknown mask_source {route!r} for {iid}")
                prompt = get_prompt(category) if route == "reuse_mass_material" else build_prompt(category)
                instances = segment_by_text(image, prompt, *sam_model(), device=device)
                if not instances:
                    raise ValueError(f"SAM3 found no instance for {iid} with prompt {prompt!r}")
                mask = instances[0]["mask"]
            binary = (np.asarray(mask) > 0.5).astype(np.uint8) * 255
            if binary.shape != image.shape[:2]:
                raise ValueError(f"Unexpected mask dimensions for {iid}: {binary.shape}")
            _store(mask_file, _encode(".png", binary))
