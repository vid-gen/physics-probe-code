"""R2-C: P0 = cosine similarity of L2-normalised raw Sparsh features (no training).

For sparsh-dino-base / sparsh-dino-small x {patch_mean, register} x {frame, seq} x fold 0..4 (split seed 0) writes
outputs/R2/sims/P0_<enc>_<pool>_<level>_seed0_fold<k>.parquet
  = all columns of outputs/R1/pairs/<level>_seed0_fold<k>.parquet (same row order) + sim (float32).

frame level: the item is one uniform5 frame (id = frame_id);
seq level:   the item is one sequence; feature = mean of its uniform5 frame features
             (mean first, then L2-normalise).

Usage: PYTHONPATH=src python scripts/20_eval_p0.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

R1 = ROOT / "outputs" / "R1"
SIMS = ROOT / "outputs" / "R2" / "sims"
ENCODERS = ["sparsh-dino-base", "sparsh-dino-small"]
POOLS = ["patch_mean", "register"]
LEVELS = ["frame", "seq"]
SEED = 0
FOLDS = range(5)


def item_features(feats: np.ndarray, index: pd.DataFrame, level: str) -> tuple[np.ndarray, dict]:
    """L2-normalised features of the uniform5 items at the given level + id -> row lookup."""
    u5 = index[index.uniform5 & index.usable_pair]
    if level == "frame":
        ids = u5.frame_id.to_numpy()
        x = feats[u5.feat_row.to_numpy()].astype(np.float64)
    else:
        codes, ids = pd.factorize(u5.sequence_id, sort=True)
        ids = np.asarray(ids)
        x = np.zeros((len(ids), feats.shape[1]), dtype=np.float64)
        np.add.at(x, codes, feats[u5.feat_row.to_numpy()].astype(np.float64))
        cnt = np.bincount(codes, minlength=len(ids))
        if not np.all(cnt == 5):
            raise ValueError(f"expected 5 uniform5 frames per sequence, got {np.unique(cnt)}")
        x /= cnt[:, None]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, {k: i for i, k in enumerate(ids)}


def main() -> None:
    t0 = time.time()
    SIMS.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(R1 / "features" / "index.parquet")
    written = []
    for enc in ENCODERS:
        for pool in POOLS:
            feats = np.load(R1 / "features" / f"{enc}_inmain_{pool}.npy", mmap_mode="r")
            if feats.shape[0] != len(index):
                raise ValueError("feature rows != index rows")
            for level in LEVELS:
                x, lut = item_features(np.asarray(feats), index, level)
                for k in FOLDS:
                    pairs = pd.read_parquet(R1 / "pairs" / f"{level}_seed{SEED}_fold{k}.parquet")
                    ia = np.fromiter((lut[a] for a in pairs.a_id), dtype=np.int64, count=len(pairs))
                    ib = np.fromiter((lut[b] for b in pairs.b_id), dtype=np.int64, count=len(pairs))
                    sim = np.einsum("ij,ij->i", x[ia], x[ib]).astype(np.float32)
                    out = pairs.copy()
                    out["sim"] = sim
                    name = f"P0_{enc}_{pool}_{level}_seed{SEED}_fold{k}.parquet"
                    out.to_parquet(SIMS / name, index=False)
                    written.append({"file": name, "rows": len(out),
                                    "sim_mean_pos": float(sim[out.label == 1].mean()),
                                    "sim_mean_neg": float(sim[out.label == 0].mean())})
                    print(f"{name}: {len(out)} rows", flush=True)
    meta = {"n_files": len(written), "files": written, "seconds": time.time() - t0,
            "definition": "cos of L2-normalised features; seq = mean of uniform5 frame "
                          "features then L2-normalise; float64 compute, float32 stored"}
    (ROOT / "outputs" / "R2" / "p0_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done: {len(written)} files in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
