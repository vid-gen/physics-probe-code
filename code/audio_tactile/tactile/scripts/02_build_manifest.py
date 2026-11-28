"""R1-A: build outputs/R1/manifest.parquet (+ manifest_stats.json, duplicate groups).

Usage: python scripts/02_build_manifest.py [--stats-only]
  --stats-only  recompute manifest_stats.json from the existing manifest.parquet
                (runtime fields are carried over from the previous stats file)
  --out=DIR     write to DIR instead of outputs/R1 (used for the determinism re-run)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from touch_probe.data_rct import build_manifest, manifest_stats

OUT_DEFAULT = ROOT / "outputs" / "R1"


def main() -> None:
    t0 = time.time()
    out_arg = [a for a in sys.argv[1:] if a.startswith("--out=")]
    out_dir = Path(out_arg[0].split("=", 1)[1]) if out_arg else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--stats-only" in sys.argv:
        df = pd.read_parquet(out_dir / "manifest.parquet")
        info = json.loads((out_dir / "manifest_stats.json").read_text())
    else:
        df, info = build_manifest()
        tmp = out_dir / "manifest.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(out_dir / "manifest.parquet")
        (out_dir / "manifest_duplicate_groups.json").write_text(
            json.dumps(info["duplicate_groups"], indent=2))
    t_manifest = time.time() - t0
    stats = manifest_stats(df)
    stats["category_overrides_applied"] = info["category_overrides_applied"]
    if "--stats-only" in sys.argv:
        stats["runtime_s_manifest"] = info.get("runtime_s_manifest")
        stats["runtime_s_total"] = info.get("runtime_s_total")
    else:
        stats["runtime_s_manifest"] = round(t_manifest, 1)
        stats["runtime_s_total"] = round(time.time() - t0, 1)
    (out_dir / "manifest_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps({k: stats[k] for k in ("n_frames", "n_sequences", "n_materials",
                                            "exclude_reason", "usable_pair", "usable_force")},
                     indent=1))
    print(f"manifest written in {t_manifest:.1f}s, total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
