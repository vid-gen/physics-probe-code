"""Extract frozen Sparsh features (sparsh-dino-base, sparsh-dino-small) on IN-main.

Eligible frames: exclude_reason NA or "no_force", is_duplicate False.
Both encoders run on the same decoded batches; fp32, eval, no_grad, batch 64, 8 workers.

Run:
  cd <OUTPUT_ROOT>/tactile/work && \
  PYTHONPATH=src:third_party/sparsh python \
    scripts/10_extract_features.py
Outputs: outputs/R1/features/{<enc>_inmain_<pool>.npy, index.parquet, extract_meta.json}
"""

from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "sparsh"))

from touch_probe.features import build_index, extract

OUT = ROOT / "outputs/R1/features"
ENCODERS = ["sparsh-dino-base", "sparsh-dino-small"]


def main() -> None:
    t0 = time.time()
    man = pd.read_parquet(ROOT / "outputs/R1/manifest.parquet")
    index = build_index(man)
    print(f"manifest rows {len(man)}  eligible frames {len(index)}", flush=True)
    meta = extract(index, ENCODERS, OUT, batch_size=64, num_workers=8, device="cuda")
    meta["wall_seconds_script"] = time.time() - t0
    meta["manifest_rows"] = len(man)
    meta["eligible_rule"] = "exclude_reason isna or == 'no_force', and is_duplicate == False"
    meta["km2_rule"] = "same sequence_id, frame_idx = max(k-2, 0), dup_first_frame rows never partner"
    meta["n_k_lt_2_padded_with_frame0"] = int((index["frame_idx"] < 2).sum())
    meta["torch"] = torch.__version__
    (OUT / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
