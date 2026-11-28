"""S2 (additional encoders) shared input pipeline + extraction loop for new encoders / controls.

Row order: identical to ``outputs/R1/features/index.parquet`` of the original package
(29104 eligible frames). Paths are rewritten from the HPC prefix to this machine.

Input variants (single frame k = ``frame_path`` of the index row, 3 channels):
  * ``rawrgb`` : RGB frame (PIL decode)  -> rotate/crop exactly as preprocess.rotate_crop
                 (640x480 landscape -> 90 deg clockwise -> 480x640, h/w = 4/3 so no crop)
                 -> Resize((224, 224), antialias) -> ToTensor -> ImageNet mean/std
  * ``bgsub``  : preprocess.diff_image(frame, bg) (Sparsh: clip((img-bg)/255+0.5, 0, 1), same
                 rotate/crop) -> same resize/ToTensor/ImageNet normalisation
  * official touch-encoder pipelines are built in the adapters (``official_*``), they read the
    raw frame file themselves (no rotation unless the official code rotates).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from touch_probe.preprocess import diff_image, read_background_rgb, read_frame_rgb, rotate_crop

TE = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile"))
WORK = TE / "work"
SRC = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile_original_package"))
OLD_PREFIX = (os.environ.get("ORIGINAL_RCT_PREFIX", ".") + "")
NEW_PREFIX = str(TE / "data/rct/extracted")
FEAT_DIR = WORK / "outputs/R1/features"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_EXPECTED = 29104


def set_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def _rewrite(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(OLD_PREFIX, NEW_PREFIX, regex=False)


def load_index(check_exists: bool = False) -> pd.DataFrame:
    """Original index (SRC) with rewritten paths; cross-checked against WORK index if present."""
    idx = pd.read_parquet(SRC / "outputs/R1/features/index.parquet")
    for c in ("frame_path", "background_path", "km2_frame_path"):
        idx[c] = _rewrite(idx[c])
    assert len(idx) == N_EXPECTED, len(idx)
    assert (idx["feat_row"].to_numpy() == np.arange(len(idx))).all()
    w = FEAT_DIR / "index.parquet"
    if w.exists():
        wi = pd.read_parquet(w, columns=["feat_row", "frame_id"])
        if len(wi) != len(idx) or not (wi["frame_id"].to_numpy() == idx["frame_id"].to_numpy()).all():
            raise RuntimeError(f"WORK index {w} not row-aligned with SRC index")
    if check_exists:
        miss = [p for p in pd.unique(pd.concat([idx.frame_path, idx.background_path, idx.km2_frame_path]))
                if not os.path.exists(p)]
        if miss:
            raise FileNotFoundError(f"{len(miss)} missing files, e.g. {miss[:3]}")
    return idx


def imagenet_tf(size: int = 224) -> Callable:
    return transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class FrameDataset(Dataset):
    """Returns (dict variant -> tensor, row). ``variants``: names -> fn(frame_rgb, bg_rgb, rec),
    rec = {"frame_path", "km2_frame_path", "background_path"} of the row."""

    def __init__(self, index: pd.DataFrame, variants: dict[str, Callable]):
        self.fk = index["frame_path"].tolist()
        self.km2 = index["km2_frame_path"].tolist()
        self.bg = index["background_path"].tolist()
        self.variants = variants
        self._bg: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.fk)

    def __getitem__(self, i: int):
        bgp = self.bg[i]
        if bgp not in self._bg:
            self._bg[bgp] = read_background_rgb(bgp)
        fr = read_frame_rgb(self.fk[i])
        rec = {"frame_path": self.fk[i], "km2_frame_path": self.km2[i], "background_path": bgp}
        return {k: fn(fr, self._bg[bgp], rec) for k, fn in self.variants.items()}, i


def v_rawrgb(tf: Callable) -> Callable:
    return lambda fr, bg, p: tf(Image.fromarray(rotate_crop(fr)).convert("RGB"))


def v_bgsub(tf: Callable) -> Callable:
    return lambda fr, bg, p: tf(Image.fromarray(diff_image(fr, bg)).convert("RGB"))


def v_official_file(tf: Callable) -> Callable:
    """Official touch-encoder pipelines: open the frame file with PIL .convert('RGB'), no rotation."""
    def fn(fr, bg, rec):
        with open(rec["frame_path"], "rb") as f:
            im = Image.open(f).convert("RGB")
        return tf(im)
    return fn


def v_inmain() -> Callable:
    """Original IN-main 6-channel input (touch_probe.preprocess.make_input), no normalisation."""
    from touch_probe.preprocess import make_input
    return lambda fr, bg, rec: make_input(rec["frame_path"], rec["km2_frame_path"], rec["background_path"], bg=bg)


def sha256_file(p: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_extraction(
    index: pd.DataFrame,
    variants: dict[str, Callable],
    model_fn: Callable[[str, torch.Tensor], dict[str, torch.Tensor]],
    batch_size: int = 64,
    num_workers: int = 4,
    device: str = "cuda",
    log=print,
    limit: int | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """model_fn(variant, x) -> {feature_key: [B, D]}; returns {(variant, key): [N, D] fp32}."""
    set_fp32()
    if limit is not None:
        index = index.iloc[:limit]
    ds = FrameDataset(index, variants)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    pin_memory=True, persistent_workers=False)
    n = len(index)
    feats: dict[tuple[str, str], np.ndarray] = {}
    seen = np.zeros(n, dtype=bool)
    t0 = time.time()
    for b, (xs, idx) in enumerate(dl):
        idx = idx.numpy()
        for v, x in xs.items():
            out = model_fn(v, x.to(device, non_blocking=True).float())
            for k, t in out.items():
                a = t.float().cpu().numpy()
                if (v, k) not in feats:
                    feats[(v, k)] = np.full((n, a.shape[1]), np.nan, dtype=np.float32)
                feats[(v, k)][idx] = a
        seen[idx] = True
        if b % 50 == 0 or b == len(dl) - 1:
            log(f"batch {b + 1}/{len(dl)} elapsed {time.time() - t0:.1f}s", flush=True)
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    for key, a in feats.items():
        if not np.isfinite(a).all():
            raise RuntimeError(f"non-finite features {key}")
    return feats


def save_features(feats: dict[str, np.ndarray], meta: dict, enc: str, log=print) -> dict:
    """feats: file stem -> array. Writes npy (no overwrite), returns manifest dict."""
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for stem, a in feats.items():
        p = FEAT_DIR / f"{stem}.npy"
        if p.exists():
            raise FileExistsError(f"{p} exists (rule: no overwrite)")
        assert a.dtype == np.float32 and a.shape[0] == N_EXPECTED, (stem, a.dtype, a.shape)
        np.save(p, a)
        files[stem] = {"path": str(p), "rows": int(a.shape[0]), "dim": int(a.shape[1]),
                       "sha256": sha256_file(p)}
        log(f"saved {p} {a.shape}", flush=True)
    out = TE / "work/outputs" / f"setup_{enc}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "files": files}
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta
