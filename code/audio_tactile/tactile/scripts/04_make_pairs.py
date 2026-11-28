"""R1-A: evaluation pairs in the test materials of each fold of mat5fold_seed0
-> outputs/R1/pairs/{frame,seq}_seed0_fold{k}.parquet (+ pairs_summary.csv).

frame level: usable_pair & uniform5 frames (id = frame_id);
seq level:   usable_pair sequences (id = sequence_id).
RNG: np.random.default_rng([split_seed, fold, level]) with level 0 = frame, 1 = seq.

Usage: python scripts/04_make_pairs.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from touch_probe.pairs import build_pairs, frame_items, seq_items

R1 = ROOT / "outputs" / "R1"
SPLIT_SEED = 0
LEVELS = {"frame": (0, frame_items), "seq": (1, seq_items)}


def main() -> None:
    t0 = time.time()
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{SPLIT_SEED}.parquet")
    out_dir = R1 / "pairs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for fold in sorted(split.fold.unique()):
        test_mats = sorted(split.loc[(split.fold == fold) & (split.role == "test"), "material_id"])
        for level, (code, item_fn) in LEVELS.items():
            items = item_fn(manifest, test_mats)
            rng = np.random.default_rng([SPLIT_SEED, int(fold), code])
            pairs = build_pairs(items, int(fold), rng)
            pairs.to_parquet(out_dir / f"{level}_seed{SPLIT_SEED}_fold{fold}.parquet", index=False)
            pos = pairs[pairs.label == 1]
            neg = pairs[pairs.label == 0]
            summary.append({
                "level": level, "seed": SPLIT_SEED, "fold": int(fold),
                "n_test_materials": len(test_mats), "n_items": len(items),
                "n_pos": len(pos), "n_neg": len(neg),
                "pos_same_sensor_frac": pos.same_sensor.mean(),
                "neg_same_sensor_frac": neg.same_sensor.mean(),
                "neg_same_category7_frac": neg.same_category7.mean(),
                "n_neg_same_category7": int(neg.same_category7.sum()),
            })
            print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(out_dir / "pairs_summary.csv", index=False)
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
