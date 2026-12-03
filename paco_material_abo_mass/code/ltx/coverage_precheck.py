#!/usr/bin/env python
"""LTX-2.5 grid coverage pre-check from masks only (no model).

Same geometry as the frozen 00_extract.py: common.letterbox_mask (centered square, nearest-exact to side) +
common.patch_occupancy on the LTX token grid (32 px per token).  PACO material: side 512 -> 16x16.  ABO mass136:
side 256 -> 8x8 (soft occupancy pooling; an image is unusable only if all occupancies are 0).
Per instance: n_hard (occ >= 0.5), max_occ, n_argmax (patches tied at max_occ, occ>0), occ_sum.
Output: <out>/paco_ltx_coverage.parquet, <out>/mass_ltx_coverage.parquet, <out>/coverage_summary.json
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
C_REPO = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(C_REPO / "src"))
from mass_probe.v2_fair import common as C

OUT = Path(sys.argv[1])
torch.set_num_threads(1)


class DS(torch.utils.data.Dataset):
    def __init__(self, table, side, grid):
        self.t, self.side, self.grid = table, side, grid
        self.groups = table.part_groups(0, 1, 1)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        rows = [r for g in self.groups[i] for r in (g if isinstance(g, list) else [g])]
        df = self.t.df
        out = []
        try:
            from PIL import Image
            if self.t.task == "mass136":
                r = rows[0]
                _x, m = C.load_mass_image_and_mask(df.loc[r, "rgb_abspath"], df.loc[r, "mask_abspath"], self.side, "tv_bilinear_aa")
                ms = [m]
            else:
                hw = Image.open(df.loc[rows[0], "rgb_abspath"]).size[::-1]
                ms = []
                for r in rows:
                    try:
                        ms.append(C.letterbox_mask(C.read_mask_binary(df.loc[r, "mask_abspath"], expect_hw=hw), self.side))
                    except Exception as e:
                        ms.append(repr(e)[:200])
            for r, m in zip(rows, ms):
                if isinstance(m, str):
                    out.append((int(r), -1, -1.0, -1, -1.0, m))
                    continue
                occ = C.patch_occupancy(m[None].to(torch.float32), (self.grid, self.grid)).flatten(1)[0]
                mx = float(occ.max())
                out.append((int(r), int((occ >= 0.5).sum()), mx, int(((occ == occ.max()) & (occ > 0)).sum()), float(occ.sum()), ""))
        except Exception as e:
            out = [(int(r), -1, -1.0, -1, -1.0, repr(e)[:200]) for r in rows]
        return out


def run(task, side, grid):
    tb = C.load_task_table(task)
    dl = torch.utils.data.DataLoader(DS(tb, side, grid), batch_size=None, num_workers=4, collate_fn=lambda x: x)
    recs = []
    t0 = time.time()
    for i, items in enumerate(dl):
        recs.extend(items)
        if i % 2000 == 0:
            print(task, i, len(dl), round(time.time() - t0), flush=True)
    d = pd.DataFrame(recs, columns=["row", "n_hard", "max_occ", "n_argmax", "occ_sum", "error"]).sort_values("row")
    keep = ["image_id", "ann_id", "sample_id"] if task == "paco_material" else ["row_id", "sample_id", "image_id"]
    d = pd.concat([tb.df.loc[d["row"].to_numpy(), keep].reset_index(drop=True), d.reset_index(drop=True)], axis=1)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ = {}
    p = run("paco_material", 512, 16)
    p.to_parquet(OUT / "paco_ltx_coverage.parquet", index=False)
    summ["paco"] = {"n": len(p), "n_error": int((p.error != "").sum()), "n_hard_ge1": int((p.n_hard >= 1).sum()),
                    "n_zero_hard": int((p.n_hard == 0).sum()), "n_all_zero_cover": int(((p.n_hard == 0) & (p.max_occ <= 0)).sum()),
                    "n_zero_hard_tied_argmax_gt1": int(((p.n_hard == 0) & (p.n_argmax > 1)).sum())}
    m = run("mass136", 256, 8)
    m.to_parquet(OUT / "mass_ltx_coverage.parquet", index=False)
    summ["mass136"] = {"n": len(m), "n_error": int((m.error != "").sum()), "n_occ_sum_zero": int((m.occ_sum <= 0).sum()),
                       "n_hard_zero": int((m.n_hard == 0).sum())}
    (OUT / "coverage_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
