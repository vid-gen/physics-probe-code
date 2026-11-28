"""Frozen 65-frame RGB cache and canonical model frame selections."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
FRAMES_DIR = ROOT / "data/intphys_frames"
FRAMES65 = tuple(range(65))
FRAMES64 = tuple(range(64))
FRAMES32 = tuple(range(0, 64, 2))
FRAMES33 = tuple(range(0, 65, 2))
FRAMES16 = tuple(range(0, 64, 4))
CACHE_SHAPE = (65, 384, 384, 3)
PROTOCOL = "intphys_rgb65_384_rint_linspace_v1"


def source_indices(n_frames: int) -> list[int]:
    if n_frames < 1:
        raise ValueError("source has no frames")
    return np.rint(np.linspace(0, n_frames - 1, 65)).astype(int).tolist()


def cache_paths(clip_id: str, directory: Path = FRAMES_DIR) -> tuple[Path, Path]:
    if not clip_id or Path(clip_id).name != clip_id:
        raise ValueError(f"invalid clip_id: {clip_id!r}")
    return directory / f"{clip_id}.npy", directory / f"{clip_id}.json"


def load_frames(clip_id: str, indices=None) -> np.ndarray:
    """Read cached uint8 RGB frames, optionally selected in cache coordinates.

    The full cache is memory mapped read-only. A subset is a regular ndarray.
    Source-frame coordinates and resize details are in ``<clip_id>.json``.
    """
    npy, sidecar = cache_paths(clip_id)
    meta = json.loads(sidecar.read_text())
    if meta.get("protocol") != PROTOCOL:
        raise ValueError(f"cache protocol mismatch: {clip_id}")
    frames = np.load(npy, mmap_mode="r", allow_pickle=False)
    if frames.shape != CACHE_SHAPE or frames.dtype != np.uint8:
        raise ValueError(f"invalid cache shape/dtype: {clip_id}")
    if meta.get("color_space") != "RGB" or meta.get("shape") != list(CACHE_SHAPE):
        raise ValueError(f"invalid sidecar: {clip_id}")
    if indices is None:
        return frames
    selection = np.asarray(indices)
    if selection.ndim != 1 or not np.issubdtype(selection.dtype, np.integer):
        raise ValueError("indices must be a one-dimensional integer sequence")
    if np.any(selection < 0) or np.any(selection >= 65):
        raise IndexError("cache indices must lie in [0, 64]")
    return frames[selection]


def expected_metadata(row: dict) -> dict:
    is_video = Path(row["src_path"]).is_file()
    fps = float(row["fps_src"]) if row.get("fps_src") else None
    if fps is not None and not np.isfinite(fps):
        fps = None
    return {
        "protocol": PROTOCOL, "clip_id": row["clip_id"],
        "source_path": str(Path(row["src_path"]).resolve()),
        "source_indices": source_indices(int(row["n_frames_src"])),
        "n_frames_src": int(row["n_frames_src"]),
        "fps_src": fps,
        "source_width": int(row["w"]), "source_height": int(row["h"]),
        "shape": list(CACHE_SHAPE), "dtype": "uint8", "color_space": "RGB",
        "resize": {"width": 384, "height": 384, "crop": False,
                   "interpolation": "INTER_AREA" if is_video else "INTER_CUBIC"},
        "sampling": "numpy.rint(numpy.linspace(0,n_frames_src-1,65))",
    }


def validate_cache(row: dict, directory: Path = FRAMES_DIR, scan_black=False) -> dict:
    npy, sidecar = cache_paths(row["clip_id"], directory)
    expected = expected_metadata(row)
    meta = json.loads(sidecar.read_text())
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{row['clip_id']}: sidecar {key} mismatch")
    frames = np.load(npy, mmap_mode="r", allow_pickle=False)
    if frames.shape != CACHE_SHAPE or frames.dtype != np.uint8:
        raise ValueError(f"{row['clip_id']}: shape/dtype mismatch")
    black = [i for i, frame in enumerate(frames) if not np.any(frame)] if scan_black else []
    if black:
        raise ValueError(f"{row['clip_id']}: all-black frames {black}")
    return {"clip_id": row["clip_id"], "all_black_frames": len(black)}


def decode_source(row: dict) -> np.ndarray:
    """Sequential MP4 grab/retrieve; PNG sequence reads only selected frames."""
    import cv2
    cv2.setNumThreads(2)
    path = Path(row["src_path"])
    selected = source_indices(int(row["n_frames_src"]))
    target = {idx: [] for idx in selected}
    for position, idx in enumerate(selected):
        target[idx].append(position)
    result = np.empty(CACHE_SHAPE, dtype=np.uint8)

    def store(frame, index, interpolation):
        if frame is None or frame.shape[:2] != (int(row["h"]), int(row["w"])):
            raise ValueError(f"{row['clip_id']}: invalid source frame {index}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (384, 384), interpolation=interpolation)
        for position in target[index]:
            result[position] = resized

    if path.is_dir():
        files = sorted(path.glob("*.png"))
        if len(files) != int(row["n_frames_src"]):
            raise ValueError(f"{row['clip_id']}: PNG source count mismatch")
        for index in target:
            store(cv2.imread(str(files[index]), cv2.IMREAD_COLOR), index, cv2.INTER_CUBIC)
    else:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"cannot open {path}")
        index = 0
        try:
            while capture.grab():
                if index in target:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"{row['clip_id']}: retrieve failed at {index}")
                    store(frame, index, cv2.INTER_AREA)
                index += 1
        finally:
            capture.release()
        if index != int(row["n_frames_src"]):
            raise ValueError(f"{row['clip_id']}: decoded {index}, expected {row['n_frames_src']}")
    return result


def build_cache(row: dict, directory: Path = FRAMES_DIR) -> str:
    try:
        validate_cache(row, directory)
        return "skipped"
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        pass
    result = decode_source(row)
    if any(not np.any(frame) for frame in result):
        raise ValueError(f"{row['clip_id']}: decoded an all-black frame")
    directory.mkdir(parents=True, exist_ok=True)
    npy, sidecar = cache_paths(row["clip_id"], directory)
    npy_tmp = npy.with_suffix(".npy.tmp")
    json_tmp = sidecar.with_suffix(".json.tmp")
    with npy_tmp.open("wb") as file:
        np.save(file, result, allow_pickle=False)
    json_tmp.write_text(json.dumps(expected_metadata(row), ensure_ascii=False, indent=2) + "\n")
    os.replace(npy_tmp, npy)
    os.replace(json_tmp, sidecar)
    return "built"
