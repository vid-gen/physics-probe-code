"""Per-instance coverage info (depends only on masks and the model patch grid, not on features; CPU): MiniMax-H3 PACO,
512 input, 16x16 grid (32 pixels per patch).

Image reading / letterbox / mask resizing are exactly as in extraction (common.GroupDataset); coverage ratio =
mask_pooling.patch_occupancy (the same function as in extraction).
Output parquet (row order = PACO manifest, 41249 rows): sample_id, image_id, ann_id, mask_ok, n_hard, occ_sum, max_occ,
  n_maxcover, fallback_used (n_hard==0 and max_occ>0), zero_cover (max_occ==0), valid_strict (original rule n_hard>=1 and
  image read OK), valid_fallback (valid_strict or fallback used and image read OK).
usage: python cover_info.py --out <parquet> [--side 512 --grid 16 --num-workers 4]
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))

import numpy as np
import pandas as pd
import torch

import mass_probe.v2_fair.common as C
from mass_probe.features.mask_pooling import patch_occupancy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=512)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    table = C.load_task_table("paco_material", limit=a.limit)
    n = len(table.df)
    ds = C.GroupDataset(table, table.groups, a.side, "tv_bilinear_aa")
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=a.num_workers,
                                     collate_fn=C.collate_groups)
    out = {k: np.zeros(n, dt) for k, dt in [("mask_ok", bool), ("n_hard", np.int32), ("occ_sum", np.float32),
                                            ("max_occ", np.float32), ("n_maxcover", np.int32)]}
    errors = []
    for bi, items in enumerate(dl):
        for it in items:
            errors.extend(it["errors"])
            if it["x"] is None:
                continue
            occ = patch_occupancy(it["masks"].to(torch.float32), (a.grid, a.grid)).flatten(1)
            hard = (occ >= C.MATERIAL_OCCUPANCY_THRESHOLD).to(torch.float32)
            mx = occ.max(dim=1, keepdim=True).values
            rows = np.asarray(it["rows"], np.int64)
            out["mask_ok"][rows] = np.asarray(it["ok"], bool)
            out["n_hard"][rows] = hard.sum(1).numpy().astype(np.int32)
            out["occ_sum"][rows] = occ.sum(1).numpy()
            out["max_occ"][rows] = mx[:, 0].numpy()
            out["n_maxcover"][rows] = ((occ == mx) & (mx > 0)).sum(1).numpy().astype(np.int32)
        if (bi + 1) % 200 == 0:
            print(f"  batch {bi + 1}/{len(dl)}", flush=True)
    df = table.df[["sample_id", "image_id", "ann_id", "is_part", "material"]].copy().reset_index(drop=True)
    for k, v in out.items():
        df[k] = v
    df["valid_strict"] = (df["n_hard"] >= 1) & df["mask_ok"]
    df["fallback_used"] = (df["n_hard"] == 0) & (df["max_occ"] > 0)
    df["zero_cover"] = df["max_occ"] <= 0
    df["valid_fallback"] = df["valid_strict"] | (df["fallback_used"] & df["mask_ok"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    summ = {"n_rows": n, "n_valid_strict": int(df.valid_strict.sum()), "n_fallback_used": int(df.fallback_used.sum()),
            "n_zero_cover": int(df.zero_cover.sum()), "n_mask_fail": int((~df.mask_ok).sum()),
            "n_valid_fallback": int(df.valid_fallback.sum()), "n_errors": len(errors),
            "fallback_ties_gt1": int(((df.n_maxcover > 1) & df.fallback_used).sum()),
            "sample_ids_sha256": C.sha256_strings(table.sample_ids)}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps({**summ, "errors": errors}, indent=1, default=str))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
