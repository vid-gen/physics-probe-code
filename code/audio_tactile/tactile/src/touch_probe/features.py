"""Batch feature extraction (frozen Sparsh, IN-main input) over manifest frame rows.

Eligible frames: ``exclude_reason`` is NA or ``"no_force"``
and ``is_duplicate`` is False. For frame k of a sequence, frame_{k-2} is the manifest row of the
same ``sequence_id`` with ``frame_idx == max(k - 2, 0)`` (frame_idx: z descending, 0 = first
contact; ``dup_first_frame`` rows have NA frame_idx and are never used as the k-2 partner).

Outputs (one shared index for all encoders / poolings):
  <out_dir>/<enc>_inmain_<pool>.npy     float32 [N, D]
  <out_dir>/index.parquet               row i <-> npy row i (manifest_row = manifest row position)
"""

from __future__ import annotations
import os

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from touch_probe.encoders import POOLS, load_encoder
from touch_probe.preprocess import make_input, read_background_rgb

DATA_ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/data/rct/extracted/rct_dataset"))
ALLOWED_EXCLUDE = {"no_force"}
DUP_FIRST = "dup_first_frame"


def resolve(path: str | Path, data_root: Path = DATA_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else data_root / p


def has_label(exclude_reason: pd.Series, label: str) -> pd.Series:
    """exclude_reason may be ';'-joined; True where ``label`` is one of the labels."""
    return exclude_reason.fillna("").astype(str).str.split(";").apply(lambda xs: label in xs)


def eligible_mask(manifest: pd.DataFrame) -> pd.Series:
    er = manifest["exclude_reason"]
    ok_reason = er.isna() | er.isin(ALLOWED_EXCLUDE)
    return ok_reason & ~manifest["is_duplicate"].astype(bool)


def build_index(manifest: pd.DataFrame) -> pd.DataFrame:
    """Eligible frames in manifest order, with the resolved frame_{k-2} partner."""
    man = manifest.reset_index(drop=True)
    elig = man[eligible_mask(man)].copy()
    elig.insert(0, "manifest_row", elig.index.to_numpy())

    if elig["frame_idx"].isna().any():
        raise ValueError("eligible frames with NA frame_idx")
    partners = man[man["frame_idx"].notna() & ~has_label(man["exclude_reason"], DUP_FIRST)]
    partners = partners.assign(frame_idx=partners["frame_idx"].astype(int))
    key = partners.set_index(["sequence_id", "frame_idx"])["frame_path"]
    if not key.index.is_unique:
        dups = key.index[key.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"(sequence_id, frame_idx) not unique among partner rows, e.g. {dups}")
    km2_idx = np.maximum(elig["frame_idx"].to_numpy().astype(int) - 2, 0)
    lookup = list(zip(elig["sequence_id"].to_numpy(), km2_idx))
    missing = [t for t in lookup if t not in key.index]
    if missing:
        raise ValueError(f"{len(missing)} frames have no k-2 partner, e.g. {missing[:5]}")
    elig["km2_frame_idx"] = km2_idx
    elig["km2_frame_path"] = key.loc[lookup].to_numpy()
    elig = elig.reset_index(drop=True)
    elig.insert(0, "feat_row", np.arange(len(elig)))
    return elig


class InMainDataset(Dataset):
    def __init__(self, index: pd.DataFrame, data_root: Path = DATA_ROOT):
        self.fk = index["frame_path"].tolist()
        self.fkm2 = index["km2_frame_path"].tolist()
        self.bg = index["background_path"].tolist()
        self.root = data_root
        self._bg_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.fk)

    def __getitem__(self, i: int):
        bgp = self.bg[i]
        if bgp not in self._bg_cache:
            self._bg_cache[bgp] = read_background_rgb(resolve(bgp, self.root))
        x = make_input(
            resolve(self.fk[i], self.root),
            resolve(self.fkm2[i], self.root),
            resolve(bgp, self.root),
            bg=self._bg_cache[bgp],
        )
        return x, i


def set_fp32() -> None:
    """Strict fp32 (no TF32 for matmul / cuDNN conv)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def extract(
    index: pd.DataFrame,
    encoder_names: list[str],
    out_dir: Path,
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = "cuda",
    data_root: Path = DATA_ROOT,
    log=print,
) -> dict:
    """Run all encoders on the same batches (images decoded once). Returns timing/meta dict."""
    set_fp32()
    out_dir.mkdir(parents=True, exist_ok=True)
    encs = {n: load_encoder(n, device) for n in encoder_names}
    n = len(index)
    feats = {
        (e, p): np.full((n, encs[e].dim), np.nan, dtype=np.float32) for e in encs for p in POOLS
    }
    ds = InMainDataset(index, data_root)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    gpu_time = dict.fromkeys(encs, 0.0)
    seen = np.zeros(n, dtype=bool)
    t0 = time.time()
    n_batches = len(dl)
    for b, (x, idx) in enumerate(dl):
        x = x.to(device, non_blocking=True).float()
        idx = idx.numpy()
        for e, enc in encs.items():
            torch.cuda.synchronize()
            ts = time.time()
            out = enc(x)
            torch.cuda.synchronize()
            gpu_time[e] += time.time() - ts
            for p in POOLS:
                feats[(e, p)][idx] = out[p].float().cpu().numpy()
        seen[idx] = True
        if b % 50 == 0 or b == n_batches - 1:
            log(f"batch {b + 1}/{n_batches}  elapsed {time.time() - t0:.1f}s")
    wall = time.time() - t0
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    files = {}
    for (e, p), arr in feats.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in {e}/{p}")
        fname = out_dir / f"{e}_inmain_{p}.npy"
        np.save(fname, arr)
        files[f"{e}/{p}"] = {"path": str(fname), "shape": list(arr.shape), "dtype": str(arr.dtype)}
    index.to_parquet(out_dir / "index.parquet", index=False)
    return {
        "n_frames": n,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "wall_seconds_total": wall,
        "gpu_forward_seconds": gpu_time,
        "files": files,
        "strict_load": {
            e: {"missing": enc.missing_keys, "unexpected": enc.unexpected_keys}
            for e, enc in encs.items()
        },
        "precision": "fp32 (allow_tf32=False for matmul and cudnn)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
