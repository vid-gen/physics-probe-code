"""R1-A: material-disjoint 5-fold splits, seeds 0/1/2 -> outputs/R1/splits/mat5fold_seed{s}.parquet.

Usage: python scripts/03_make_splits.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from touch_probe.splits import make_material_splits

R1 = ROOT / "outputs" / "R1"
SEEDS = (0, 1, 2)


def main() -> None:
    t0 = time.time()
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    out_dir = R1 / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_cat = manifest.drop_duplicates("material_id").set_index("material_id").category7
    summary = []
    for seed in SEEDS:
        sp = make_material_splits(manifest, seed)
        sp.to_parquet(out_dir / f"mat5fold_seed{seed}.parquet", index=False)
        sp["category7"] = sp.material_id.map(mat_cat)
        for (fold, role), g in sp.groupby(["fold", "role"]):
            row = {"seed": seed, "fold": fold, "role": role, "n_materials": len(g)}
            row.update(g.category7.value_counts().to_dict())
            summary.append(row)
    summ = pd.DataFrame(summary).fillna(0)
    cat_cols = sorted(c for c in summ.columns if c not in ("seed", "fold", "role", "n_materials"))
    summ[cat_cols] = summ[cat_cols].astype(int)
    summ = summ[["seed", "fold", "role", "n_materials", *cat_cols]]
    summ.to_csv(out_dir / "split_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
