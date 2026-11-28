#!/usr/bin/env python
"""Phase 0: audit the mass136 ABO dataset (50 categories) and freeze numeric records.

Writes human-readable NUMBERS (not latents):
  <out>/phase0_data_audit.json     overall counts / mass / leakage / filter / decisions
  <out>/phase0_percategory.csv     per-category count, mass stats, multi-instance frac, post-filter count

PYTHONPATH=src python scripts/06_audit_mass136.py \
  --data-root /legacy_project_root/data/ABO_derived/mass136_dataset \
  --out results/abo_mass136
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FG_LO, FG_HI, SCORE_MIN = 0.02, 0.90, 0.5


def audit(data_root: Path, out: Path) -> dict:
    df = pd.read_csv(data_root / "_manifest.csv")
    out.mkdir(parents=True, exist_ok=True)
    n = len(df)
    lg = np.log2(df.mass_kg.where(df.mass_kg > 0))

    img_cat = df.groupby("image_id").category.nunique()
    img_item = df.groupby("image_id").item_id.nunique()
    item_imgs = df.groupby("item_id").image_id.nunique()
    mass_span = df.groupby("image_id").mass_kg.nunique()

    keep = (df.mass_kg > 0) & df.fg_ratio.between(FG_LO, FG_HI) & (df.main_score >= SCORE_MIN)
    q = df[keep]
    q1 = q[q.num_instances == 1]

    report = {
        "data_root": str(data_root),
        "n_rows": int(n),
        "n_unique_image_id": int(df.image_id.nunique()),
        "n_unique_item_id": int(df.item_id.nunique()),
        "n_categories": int(df.category.nunique()),
        "status_counts": {str(k): int(v) for k, v in df.status.value_counts().items()},
        "num_instances_counts": {
            str(k): int(v) for k, v in df.num_instances.value_counts().sort_index().items()
        },
        "mass_kg_quantiles": {str(p): float(df.mass_kg.quantile(p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)},
        "log2_mass_range": [float(lg.min()), float(lg.max())],
        "n_mass_nonpositive": int((df.mass_kg <= 0).sum()),
        "leakage": {
            "image_id_in_multiple_categories": int((img_cat > 1).sum()),
            "image_id_shared_by_multiple_items": int((img_item > 1).sum()),
            "image_id_duplicate_rows": int(n - df.image_id.nunique()),
            "image_id_inconsistent_mass": int((mass_span > 1).sum()),
            "items_with_multiple_images": int((item_imgs > 1).sum()),
            "max_images_per_item": int(item_imgs.max()),
        },
        "quality_filter": {"fg_lo": FG_LO, "fg_hi": FG_HI, "score_min": SCORE_MIN},
        "fg_ratio_lt_lo": int((df.fg_ratio < FG_LO).sum()),
        "fg_ratio_gt_hi": int((df.fg_ratio > FG_HI).sum()),
        "main_score_lt_min": int((df.main_score < SCORE_MIN).sum()),
        "n_after_filter_all_instances": int(len(q)),
        "n_after_filter_single_instance": int(len(q1)),
        "n_categories_after_filter": int(q.category.nunique()),
        "n_categories_after_filter_single_instance": int(q1.category.nunique()),
        "n_categories_ge15_after_filter": int((q.category.value_counts() >= 15).sum()),
        "decisions": {
            "D3_material_M4": "dropped (dataset has no material field)",
            "D4_multi_instance": "keep all instances (~2053)",
            "D5_scale": "full dataset",
            "D6_label": "log2(mass_kg)",
        },
    }

    g = df.groupby("category")
    per = pd.DataFrame(
        {
            "count": g.size(),
            "mass_mean": g.mass_kg.mean(),
            "mass_std": g.mass_kg.std(),
            "mass_min": g.mass_kg.min(),
            "mass_max": g.mass_kg.max(),
            "mass_nunique": g.mass_kg.nunique(),
            "multi_instance_frac": g["num_instances"].apply(lambda x: float((x > 1).mean())),
            "count_after_filter": q.groupby("category").size(),
        }
    )
    per["mass_cv"] = per.mass_std / per.mass_mean
    per["count_after_filter"] = per["count_after_filter"].fillna(0).astype(int)
    per = per.sort_values("count", ascending=False)
    per.to_csv(out / "phase0_percategory.csv")
    (out / "phase0_data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="/legacy_project_root/data/ABO_derived/mass136_dataset")
    p.add_argument("--out", default="results/abo_mass136")
    args = p.parse_args()

    rep = audit(Path(args.data_root), Path(args.out))
    print(f"[audit] rows={rep['n_rows']} cats={rep['n_categories']} unique_image_id={rep['n_unique_image_id']}")
    print(
        f"[audit] leakage: cross_cat={rep['leakage']['image_id_in_multiple_categories']} "
        f"shared_item={rep['leakage']['image_id_shared_by_multiple_items']} "
        f"inconsistent_mass={rep['leakage']['image_id_inconsistent_mass']} "
        f"items_multi_img={rep['leakage']['items_with_multiple_images']}"
    )
    print(
        f"[audit] after filter: all={rep['n_after_filter_all_instances']} "
        f"single={rep['n_after_filter_single_instance']} "
        f"cats={rep['n_categories_after_filter']} cats>=15={rep['n_categories_ge15_after_filter']}"
    )
    print(f"[audit] wrote {args.out}/phase0_data_audit.json + phase0_percategory.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
