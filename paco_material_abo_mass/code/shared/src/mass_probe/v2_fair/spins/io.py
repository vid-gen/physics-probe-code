"""ABO spins inputs: manifest rows, frame files, fused masks F, global shard plan.

Functions marked "copied from v1" are verbatim copies (modulo names) of
``scripts/78_extract_abo_spins_wan.py`` (the v1 Wan spins extractor), so that the frame / mask
handling is identical to the Wan spins block without importing a numbered script.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mass_probe.paths import PROJECT_ROOT

EXCLUDED_SPINS: tuple[str, ...] = ("e9097095",)
N_FRAMES_MAIN = 72
CLIPA_FRAMES: tuple[int, ...] = tuple(range(17))
FRAMES_ROOT = PROJECT_ROOT / "data/abo_spins/frames"
MASKS_ROOT = PROJECT_ROOT / "data/abo_spins/masks"
V1_WAN_REF_STORE = "features/abo_spins/ctrl1/L12"


def load_main_manifest(path: str | Path) -> pd.DataFrame:
    """Spins manifest restricted to the 6934-row main set (72 frames, ``EXCLUDED_SPINS`` dropped), row_id order."""
    m = pd.read_parquet(path)
    m = m[(m["n_frames"] == N_FRAMES_MAIN) & ~m["spin_id"].astype(str).isin(EXCLUDED_SPINS)]
    return m.sort_values("row_id", kind="stable").reset_index(drop=True)


def frame_files(frames_root: Path, spin_id: str) -> list[Path]:
    """Copied from v1 scripts/78 ``_frame_files``: spin frames sorted by azimuth index (flat or ``<xx>/<id>`` layout)."""
    for d in (frames_root / spin_id, frames_root / spin_id[:2] / spin_id):
        if d.is_dir():
            files = sorted(d.glob(f"{spin_id}_*.jpg"), key=lambda p: int(re.findall(r"_(\d+)\.jpg$", p.name)[0]))
            if files:
                return files
    raise FileNotFoundError(f"no frames for spin {spin_id} under {frames_root}")


def npz_rules_version(z) -> int | None:
    """Copied from v1 scripts/78 ``_npz_rules_version``."""
    if "rules_version" in z.files:
        return int(np.asarray(z["rules_version"]).ravel()[0])
    if "meta" in z.files:
        try:
            v = json.loads(str(z["meta"])).get("rules_version")
            return None if v is None else int(v)
        except (ValueError, TypeError):
            return None
    return None


def load_F_masks(masks_root: Path, spin_id: str, frame_ids: list[int], device, width: int,
                 height: int | None = None) -> tuple[list[torch.Tensor], dict]:
    """Copied from v1 scripts/78 ``_load_F_masks``: fused masks F (``F_bits`` big-endian bits + ``shape``) for
    ``frame_ids`` -> (list of bool ``[H, W]`` on ``device``, info).  GPU unpack via ``spins_mask.unpackbits_gpu``."""
    from mass_probe.video import spins_mask as sm

    path = masks_root / f"{spin_id}.npz"
    with np.load(path, allow_pickle=False) as z:
        key = "F_bits" if "F_bits" in z.files else "F"
        packed = torch.from_numpy(np.ascontiguousarray(z[key])).to(device)
        info = {"rules_version": npz_rules_version(z), "npz_bytes": path.stat().st_size}
        if "shape" in z.files:
            n, h, w = (int(v) for v in z["shape"])
            if w != int(width) or packed.shape[1] != h or (height is not None and h != int(height)):
                raise ValueError(f"{spin_id}: npz shape {(n, h, w)} vs frame {(height, width)}")
    m = sm.unpackbits_gpu(packed, int(width))
    return [m[i].bool() for i in frame_ids], info


def spin_ready(sid: str, frames_root: Path, masks_dir: Path, need_rules: int | None = 2) -> str | None:
    """Adapted from v1 scripts/78 ``_spin_ready`` (mask source fixed to F): None if inputs complete, else reason."""
    d = frames_root / sid
    if not d.is_dir():
        return "frames_dir_missing"
    files = list(d.glob(f"{sid}_*.jpg"))
    if len(files) < N_FRAMES_MAIN or any(f.stat().st_size == 0 for f in files):
        return f"frames_{len(files)}"
    p = masks_dir / f"{sid}.npz"
    if not p.is_file():
        return "mask_missing"
    try:
        with np.load(p, allow_pickle=False) as z:
            if "F_bits" not in z.files and "F" not in z.files:
                return "mask_no_F"
            if "done" in z.files and not bool(np.asarray(z["done"]).ravel()[0]):
                return "mask_not_done"
            if need_rules is not None:
                rv = npz_rules_version(z)
                if rv is None or rv < need_rules:
                    return f"mask_rules_{rv}"
    except Exception as e:
        return f"mask_unreadable:{type(e).__name__}"
    return None


def shard_plan(manifest: pd.DataFrame, shard_spins: int) -> list[list[str]]:
    """Copied from v1 scripts/78 ``shard_plan``: spins sorted by (sha256(spin_id), spin_id), blocks of ``shard_spins``."""
    order = manifest.assign(_h=manifest["spin_id"].map(lambda s: hashlib.sha256(str(s).encode()).hexdigest()))
    order = order.sort_values(["_h", "spin_id"], kind="stable")["spin_id"].tolist()
    return [order[i : i + shard_spins] for i in range(0, len(order), shard_spins)]


def atomic_json(path: Path, obj) -> None:
    """Copied from v1 scripts/78 ``_atomic_json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Timer:
    """Copied from v1 scripts/78 ``_Timer``: accumulated CUDA-synchronised section timings."""

    def __init__(self, device):
        self.acc: dict[str, float] = defaultdict(float)
        self.cuda = torch.device(device).type == "cuda"

    @contextlib.contextmanager
    def __call__(self, name: str):
        if self.cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        yield
        if self.cuda:
            torch.cuda.synchronize()
        self.acc[name] += time.perf_counter() - t
