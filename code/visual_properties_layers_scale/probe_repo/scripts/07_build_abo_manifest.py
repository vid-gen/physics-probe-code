#!/usr/bin/env python
"""Phase 1: build the de-duplicated, leak-free ABO apparent-mass manifest (mass136).

Writes the manifest parquet plus Phase-1 NUMBERS (not latents):
  <records>/phase1_manifest_stats.json     counts / filter reasons / split / nuisance dim
  <records>/phase1_split_by_category.csv   per-category x per-split valid-row counts

PYTHONPATH=src python scripts/07_build_abo_manifest.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mass_probe.data.abo_manifest import build_abo_manifest, manifest_summary, nuisance_matrix

DATA = "/legacy_project_root/data/ABO_derived/mass136_dataset"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default=f"{DATA}/_manifest.csv")
    p.add_argument("--dataset-root", default=DATA)
    p.add_argument("--out", default="data/manifests/abo_mass136.parquet")
    p.add_argument("--records-dir", default="results/abo_mass136")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = Path(args.records_dir)
    records.mkdir(parents=True, exist_ok=True)

    frame = build_abo_manifest(args.raw, args.dataset_root, out_path=out)
    summary = manifest_summary(frame)

    valid = frame[frame["valid"]].reset_index(drop=True)
    nmat = nuisance_matrix(valid)
    summary["nuisance_dim"] = int(nmat.shape[1])

    pc = valid[valid["product_type"] == "CELLULAR_PHONE_CASE"]["target_mass_kg"]
    summary["phone_case"] = {
        "n": int(len(pc)),
        "unique_masses": int(pc.nunique()),
        "min": float(pc.min()) if len(pc) else None,
        "max": float(pc.max()) if len(pc) else None,
        "std": float(pc.std()) if len(pc) else None,
    }

    pivot = valid.groupby(["product_type", "split"]).size().unstack(fill_value=0)
    for col in ("train", "val", "test"):
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["train", "val", "test"]]
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("total", ascending=False)
    pivot.to_csv(records / "phase1_split_by_category.csv")

    stats_path = records / "phase1_manifest_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nmanifest -> {out}  ({len(frame)} rows, {int(frame['valid'].sum())} valid)")
    print(f"stats    -> {stats_path}")
    print(f"split csv-> {records / 'phase1_split_by_category.csv'}")
    print(f"nuisance matrix: {nmat.shape} (all finite)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
