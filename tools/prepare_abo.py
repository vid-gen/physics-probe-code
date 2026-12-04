"""Build the paper's ABO inputs from official images and published manifests."""
import argparse
import math
from pathlib import Path
import shlex
import sys
import zipfile

from install_artifacts import install, read_catalog, safe_path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = Path("code/visual_properties_layers_scale/probe_repo/data/manifests")
DATA_DIR = Path("data/ABO_derived")
TASKS = ("mass", "material")


def selected_tasks(task):
    if task == "all":
        return ("mass", "material")
    if task not in TASKS:
        raise ValueError(f"Unknown ABO task: {task}")
    return (task,)


def _require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")


def _check_image_mask(image_path, mask_path):
    from PIL import Image

    for path in (image_path, mask_path):
        if not path.is_file():
            raise ValueError(f"Missing ABO input: {path}")
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        image.load()
        mask.load()
        if image.size != mask.size:
            raise ValueError(f"Image/mask size mismatch: {image_path} {image.size}, "
                             f"{mask_path} {mask.size}")
        if mask.mode not in ("1", "L", "P"):
            raise ValueError(f"Expected a single-channel ABO mask: {mask_path}")
        colors = mask.convert("L").getcolors(maxcolors=256)
        if colors is None or any(value not in (0, 255) for _, value in colors):
            raise ValueError(f"Expected a binary 0/255 ABO mask: {mask_path}")


def _sample_index(data_root, task, pd):
    """The CSV is an optional cross-check; the original parquet defines evaluation."""
    path = data_root / "samples.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype={"image_id": str})
    _require_columns(frame, ("image_id",), str(path))
    category = "category" if "category" in frame else "product_type"
    if task == "mass":
        _require_columns(frame, (category,), str(path))
    rows = {}
    for row in frame.to_dict("records"):
        key = (str(row[category]), str(row["image_id"])) if task == "mass" else str(row["image_id"])
        if key in rows:
            raise ValueError(f"Duplicate sample in {path}: {key}")
        rows[key] = row
    return rows


def _check_sample(row, samples, task):
    if samples is None:
        return
    key = ((str(row["product_type"]), str(row["image_id"]))
           if task == "mass" else str(row["image_id"]))
    if key not in samples:
        raise ValueError(f"Manifest sample is absent from samples.csv: {key}")
    sample = samples[key]
    for field in ("sample_id", "item_id", "product_type", "rgb_path", "mask_path", "split", "split_s1", "fold_s2"):
        if field in sample and field in row and str(sample[field]) != str(row[field]):
            raise ValueError(f"{field} differs between samples.csv and manifest: {key}")
    if task == "mass":
        field = "mass_kg" if "mass_kg" in sample else "target_mass_kg"
        if field in sample and not math.isclose(float(sample[field]), float(row["target_mass_kg"]),
                                               rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Mass label differs between samples.csv and manifest: {key}")
    elif "material" in sample and str(sample["material"]) != str(row["material"]):
        raise ValueError(f"Material label differs between samples.csv and manifest: {key}")
    if "valid" in sample and "valid" in row:
        recorded = str(sample["valid"]).lower()
        if recorded not in ("true", "false", "1", "0"):
            raise ValueError(f"Invalid valid flag in samples.csv: {key}")
        if (recorded in ("true", "1")) != bool(row["valid"]):
            raise ValueError(f"Validity flag differs between samples.csv and manifest: {key}")


def _check_mass(root, pd):
    path = safe_path(root, (MANIFEST_DIR / "abo_mass136.parquet").as_posix())
    frame = pd.read_parquet(path)
    _require_columns(frame, ("sample_id", "image_id", "product_type", "target_mass_kg",
                             "target_log2_mass", "valid", "split", "rgb_path", "mask_path"), str(path))
    if frame.empty or frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("ABO mass manifest must contain unique sample_id values")
    if not frame["valid"].isin([True, False]).all() or frame["valid"].isna().any():
        raise ValueError("ABO mass manifest contains an invalid validity flag")
    if not frame["split"].isin(["train", "val", "test"]).all():
        raise ValueError("ABO mass manifest contains an unknown split")
    data_root = safe_path(root, (DATA_DIR / "mass136_dataset").as_posix())
    samples = _sample_index(data_root, "mass", pd)
    for row in frame.to_dict("records"):
        mass = float(row["target_mass_kg"])
        if not math.isfinite(mass) or mass <= 0 or not math.isclose(
                math.log2(mass), float(row["target_log2_mass"]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Inconsistent mass/log2 label: {row['sample_id']}")
        _check_sample(row, samples, "mass")
        image = safe_path(data_root, str(row["rgb_path"]))
        mask = safe_path(data_root, str(row["mask_path"]))
        expected = (str(row["product_type"]), str(row["image_id"]))
        if tuple(image.relative_to(data_root).parts[:2]) != expected or tuple(
                mask.relative_to(data_root).parts[:2]) != expected:
            raise ValueError(f"Image ID does not match the input path: {row['sample_id']}")
        _check_image_mask(image, mask)
    return {"samples": len(frame), "valid": int(frame["valid"].sum()),
            "unique_images": int(frame["image_id"].nunique())}


def _check_material(root, pd):
    path = safe_path(root, (MANIFEST_DIR / "material_pair_abo.parquet").as_posix())
    frame = pd.read_parquet(path)
    _require_columns(frame, ("image_id", "material", "split_s1", "fold_s2"), str(path))
    if frame.empty or frame["image_id"].isna().any() or frame["image_id"].duplicated().any():
        raise ValueError("ABO material manifest must contain unique image_id values")
    if frame["material"].isna().any() or not frame["split_s1"].isin(["train", "val", "test"]).all():
        raise ValueError("ABO material manifest contains an invalid label or split")
    if not frame["fold_s2"].isin([0, 1, 2, 3]).all():
        raise ValueError("ABO material manifest contains an unknown held-out fold")
    data_root = safe_path(root, (DATA_DIR / "material_pair").as_posix())
    samples = _sample_index(data_root, "material", pd)
    for row in frame.to_dict("records"):
        iid = str(row["image_id"])
        _check_sample(row, samples, "material")
        _check_image_mask(safe_path(data_root, f"{iid}/orig.jpg"),
                          safe_path(data_root, f"{iid}/mask.png"))
    pair_path = safe_path(root, (MANIFEST_DIR / "material_pair_abo_pairs.parquet").as_posix())
    pairs = pd.read_parquet(pair_path)
    _require_columns(pairs, ("image_id_a", "image_id_b", "material_a", "material_b", "label"), str(pair_path))
    labels = frame.set_index("image_id")["material"]
    left = pairs["image_id_a"].map(labels)
    right = pairs["image_id_b"].map(labels)
    if left.isna().any() or right.isna().any():
        raise ValueError("ABO pair table refers to an image outside the material manifest")
    if not left.eq(pairs["material_a"]).all() or not right.eq(pairs["material_b"]).all():
        raise ValueError("ABO pair materials differ from the original image labels")
    if not pairs["label"].isin([0, 1]).all() or not left.eq(right).eq(pairs["label"].eq(1)).all():
        raise ValueError("ABO pair labels disagree with same/different material labels")
    return {"samples": len(frame), "materials": int(frame["material"].nunique()), "pairs": len(pairs)}


def check_inputs(root, task="all"):
    """Check installed files without changing labels, splits, masks, or manifests."""
    try:
        import pandas as pd
        import pyarrow  # noqa: F401 -- parquet support is required before inspecting inputs.
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise ValueError("Install ABO input dependencies: python -m pip install pandas pyarrow Pillow") from exc
    root = Path(root).resolve()
    result = {}
    for name in selected_tasks(task):
        result[name] = (_check_mass if name == "mass" else _check_material)(root, pd)
        details = ", ".join(f"{key}={value}" for key, value in result[name].items())
        print(f"ABO {name}: {details}; all referenced images and masks checked", flush=True)
    return result


def print_environment(root):
    print("Before feature extraction, set these variables in your Linux shell:")
    print("Set MODEL_ROOT and OUTPUT_ROOT to your model and result directories, then run:")
    print(f"export DATA_ROOT={shlex.quote(Path(root).resolve().as_posix())}")
    print('export MASS_PROBE_ROOT="$DATA_ROOT"')
    print('source "$DATA_ROOT/code/visual_properties_layers_scale/env.sh"')


def prepare(root, archive_dir=None, task="all", revision="main", check_only=False,
            abo_root=None, sam3_model=None, device="cuda"):
    root = Path(root).resolve()
    if not check_only:
        if abo_root is None:
            raise ValueError("Pass --abo-root pointing to the extracted official ABO data.")
        manifest_dir = safe_path(root, MANIFEST_DIR.as_posix())
        required = ["abo_mass136.parquet"]
        if "material" in selected_tasks(task):
            required.extend(["material_pair_abo.parquet", "material_pair_abo_pairs.parquet"])
        if not all((manifest_dir / name).is_file() for name in required):
            from prepare_experiment import fetch_missing

            names = ["manifests-001.zip"]
            catalog = {row["archive"]: int(row["bytes"]) for row in read_catalog(root / "ARCHIVES.csv")}
            archive_dir = Path(archive_dir).resolve() if archive_dir else root / "artifacts_download"
            fetch_missing(archive_dir, names, catalog, revision)
            install(root, archive_dir, names)
        sys.path.insert(0, str(ROOT / "code/visual_properties_layers_scale/probe_repo/src"))
        from abo_masks import rebuild

        rebuild(abo_root, manifest_dir, safe_path(root, DATA_DIR.as_posix()), selected_tasks(task),
                sam3_model, device, _check_image_mask)
    result = check_inputs(root, task)
    print_environment(root)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("mass", "material", "all"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository installation root containing the release catalogs.")
    parser.add_argument("--archive-dir", type=Path, help="Read or cache the required ZIPs here.")
    parser.add_argument("--abo-root", type=Path, help="Extracted official ABO root containing images/small and images/metadata.")
    parser.add_argument("--sam3-model", help="A SAM3 checkpoint directory or Hugging Face ID (default: facebook/sam3).")
    parser.add_argument("--device", default="cuda", help="PyTorch device for SAM3, e.g. cuda, cuda:1 or cpu.")
    parser.add_argument("--revision", default="main", help="Hugging Face dataset branch, tag, or commit.")
    parser.add_argument("--check-only", action="store_true", help="Check installed ABO inputs without downloading or installing.")
    args = parser.parse_args()
    try:
        prepare(args.root, args.archive_dir, args.task, args.revision, args.check_only,
                args.abo_root, args.sam3_model, args.device)
    except (OSError, ImportError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"ABO preparation error: {exc}\n")


if __name__ == "__main__":
    main()
