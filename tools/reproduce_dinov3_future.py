"""Evaluate the released DINOv3 ViT-L/16 fixed readouts for the three Genesis columns in Table 5."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


REPO = Path(__file__).resolve().parents[1]
SEEDS = (91801, 91802, 91803)
LAYERS = ("L06", "L12", "L18", "L24")
TARGETS = {
    "displacement": ("mass", "future_displacement", (24, 24, 20)),
    "angular-velocity": ("rotation", "future_omega", (48, 48, 48)),
    "rotation": ("rotation", "future_angle", (48, 48, 48)),
}


def load_rows(artifact_root, targets):
    manifests = list((artifact_root / "data" / "genesis").glob("*/metadata/genesis_main_manifest.csv"))
    if len(manifests) != 1:
        raise ValueError("Expected one Genesis main manifest under --artifact-root/data/genesis. "
                         "Install raw-genesis-main-001.zip in the artifact root.")
    with manifests[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scenes = {TARGETS[t][0] for t in targets}
    rows = [r for r in rows if r["task"] in scenes and any(r[f"split_{s}"] == "test" for s in SEEDS)]
    if len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("The Genesis manifest contains duplicate test episode IDs.")
    for name in targets:
        scene, _, expected_counts = TARGETS[name]
        counts = tuple(sum(r[f"split_{s}"] == "test" for r in rows if r["task"] == scene) for s in SEEDS)
        if counts != expected_counts:
            raise ValueError(f"{scene}: expected test counts {expected_counts}, found {counts}.")
    return manifests[0].parents[1], rows


def feature_file(directory, row):
    return directory / (row["episode_id"] + ".npz")


def read_features(path, row):
    with np.load(path, allow_pickle=False) as item:
        if str(item["episode_id"]) != row["episode_id"] or tuple(item["feature_axis"].tolist()) != LAYERS:
            raise ValueError(f"Feature ID or layers differ from the expected DINOv3 input in {path}.")
        if "prefix_frames" in item and int(item["prefix_frames"]) != int(row["prefix_frames"]):
            raise ValueError(f"Unexpected number of observed frames in {path}.")
        vector = item["ordered_target"]
        if vector.shape != (len(LAYERS), 1024) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid DINOv3 ordered target features in {path}.")
        profile = str(item["extraction_profile"]) if "extraction_profile" in item else None
        return vector.astype(np.float64), profile


def atomic_write(path, writer, *, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
    with NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                            delete=False, **kwargs) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            os.replace(tmp, path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def extract_features(rows, package, features_dir, weights, device):
    from dataclasses import replace

    import torch
    import torchvision
    import transformers

    pipeline = REPO / "code/genesis_states_dynamics/first_round_pipeline"
    sys.path[:0] = [str(pipeline / "src"), str(pipeline / "scripts/genesis/image_encoders")]
    import ei2_core
    from mass_probe.v2_fair.models import dinov3

    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("CUDA BF16 inference requires a compatible NVIDIA GPU and CUDA-enabled PyTorch. "
                         "Use --device cpu for a CPU check.")
    if not (weights / "config.json").is_file():
        raise ValueError(f"No DINOv3 config.json in {weights}. Supply the official local ViT-L/16 snapshot.")
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    expected = dict(model_type="dinov3_vit", hidden_size=1024, patch_size=16,
                    num_hidden_layers=24, num_register_tokens=4, num_attention_heads=16)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("The checkpoint configuration differs from DINOv3 ViT-L/16.")
    weight_file = weights / "model.safetensors"
    stats = weight_file.stat()
    profile = json.dumps(dict(model="facebook/dinov3-vitl16-pretrain-lvd1689m", device=device,
                              weights_size=stats.st_size, weights_mtime_ns=stats.st_mtime_ns,
                              torch=torch.__version__, torchvision=torchvision.__version__,
                              transformers=transformers.__version__, protocol="ordered_target_32x384_v1"),
                         sort_keys=True)
    pending = []
    for row in rows:
        path = feature_file(features_dir, row)
        if path.is_file():
            _, cached_profile = read_features(path, row)
            if cached_profile != profile:
                raise ValueError(f"{path} belongs to a different extraction setup. Use an empty --features "
                                 "directory for this run, or score a complete existing feature directory.")
        else:
            pending.append(row)
    if not pending:
        print(f"All {len(rows)} requested feature files are present.")
        return
    spec = replace(dinov3.SPECS["dinov3_vitl16"], weights_dir=str(weights))
    encoder = dinov3.build(spec, device)
    print(f"Extracting {len(pending)} clips on {device} ({len(rows) - len(pending)} already present).", flush=True)
    for index, row in enumerate(pending, 1):
        path = package / "01_数据" / row["task"] / row["episode_id"] / "video.npz"
        with np.load(path, allow_pickle=False) as clip:
            prefix = int(row["prefix_frames"])
            rgb = clip["rgb"][:prefix]
            mask = clip["target_mask"][:prefix]
        if len(rgb) != prefix or len(mask) != prefix:
            raise ValueError(f"Incomplete observation window in {path}.")
        result = ei2_core.episode_features(encoder, spec, rgb, mask, modes=("ordered",))
        vector = result["ordered_target"]
        if not np.isfinite(vector).all() or vector.shape != (len(LAYERS), 1024):
            raise ValueError(f"Unexpected pooled DINOv3 features for {row['episode_id']}.")
        # The experiment's on-disk feature store rounds to float16, with a float32 overflow fallback.
        dtype = np.float16 if np.abs(vector).max() < 6e4 else np.float32
        def save(stream):
            np.savez(stream, ordered_target=vector.astype(dtype), feature_axis=LAYERS,
                     episode_id=row["episode_id"], prefix_frames=prefix, extraction_profile=profile)
        atomic_write(feature_file(features_dir, row), save, binary=True)
        if index == 1 or index % 10 == 0 or index == len(pending):
            print(f"Extracted {index}/{len(pending)}.", flush=True)


def write_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def score(rows, targets, artifact_root, features_dir, output):
    heads = artifact_root / "readouts/interventions_editors/fixed_future_heads/dinov3_vitl16"
    if not heads.is_dir():
        raise ValueError("Install readouts-interventions-editors-001.zip under --artifact-root before scoring.")
    data, profiles = {}, set()
    for row in rows:
        path = feature_file(features_dir, row)
        if not path.is_file():
            raise ValueError(f"Missing {path.name} in {features_dir}. Run the extraction step first.")
        data[row["episode_id"]], profile = read_features(path, row)
        profiles.add(profile)
    if len(profiles) > 1:
        raise ValueError("Mixed feature extraction setups in --features. Choose one consistently generated directory.")
    prediction_rows, metrics = [], []
    for name in targets:
        scene, target, _ = TARGETS[name]
        seed_scores = []
        for seed in SEEDS:
            head_dir = heads / f"{scene}_{seed}_{target}"
            info = json.loads((head_dir / "future_head_info.json").read_text(encoding="utf-8"))
            layer = info["layer_index_0based"]
            if (info["feature_mode"] != "ordered_target" or layer not in range(len(LAYERS))
                    or info.get("layer_name", LAYERS[layer]) != LAYERS[layer]):
                raise ValueError(f"Unexpected fixed-head configuration in {head_dir}.")
            test = [r for r in rows if r["task"] == scene and r[f"split_{seed}"] == "test"]
            x = np.stack([data[r["episode_id"]][layer] for r in test])
            with np.load(head_dir / "future_head.npz", allow_pickle=False) as h:
                z = ((x - h["pp_mean"]) / h["pp_scale"]) @ h["components"].T
                prediction = (z - h["mean"]) @ h["weight"] + h["intercept"]
            truth = np.array([float(r[target]) for r in test])
            r2 = 1 - np.sum((truth - prediction) ** 2) / np.sum((truth - truth.mean()) ** 2)
            seed_scores.append(r2)
            metrics.append(dict(target=name, split=seed, n_test=len(test), r2=float(r2)))
            for row, y, p in zip(test, truth, prediction):
                prediction_rows.append(dict(target=name, split=seed, episode_id=row["episode_id"],
                                            truth=float(y), prediction=float(p)))
        mean = float(np.mean(seed_scores))
        metrics.append(dict(target=name, split="mean", n_test="", r2=mean))
        print(f"{name}: mean test R2 = {mean:.6f}")
    write_csv(output / "predictions.csv", prediction_rows)
    write_csv(output / "metrics.csv", metrics)
    print(f"Saved predictions.csv and metrics.csv to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "extract", "score"],
                        help="run extracts features and scores them, extract only builds features, score uses existing features")
    parser.add_argument("--artifact-root", type=Path, default=REPO,
                        help="directory containing installed data/ and readouts/ (default: repository root)")
    parser.add_argument("--weights", type=Path, help="local facebook/dinov3-vitl16-pretrain-lvd1689m snapshot")
    parser.add_argument("--target", choices=["all", *TARGETS], default="all")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/dinov3-future")
    parser.add_argument("--features", type=Path, help="DINOv3 ordered target NPZ directory (default: OUTPUT/features)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int, help="extract only the first N required clips for a smoke test (extract only)")
    args = parser.parse_args()
    if args.limit is not None and (args.stage != "extract" or args.limit < 1):
        parser.error("--limit requires extract and a positive clip count.")
    if args.stage != "score" and args.weights is None:
        parser.error("extract and run require --weights pointing to the official local DINOv3 ViT-L/16 snapshot.")
    targets = list(TARGETS) if args.target == "all" else [args.target]
    features = args.features or args.output / "features"
    try:
        package, rows = load_rows(args.artifact_root, targets)
        if args.stage in ("extract", "run"):
            extract_features(rows[:args.limit], package, features, args.weights, args.device)
        if args.stage in ("score", "run"):
            score(rows, targets, args.artifact_root, features, args.output)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
