"""Record which feature cell(s) the pooling fallback used for every fallback instance (CPU only, masks only).

The fallback applies to instances that have no cell covered by >= 50% of the mask: the cell(s) with the highest coverage
(> 0) are pooled; ties are averaged. Mask reading, letterboxing and the coverage function are the released ones
(mass_probe.v2_fair.common.read_mask_binary / letterbox_mask / patch_occupancy), i.e. the same geometry as extraction.

usage: python fallback_cells.py --side 512 --grid 16 --instances <csv with image_id,ann_id> --out <csv>
Cells are given as row,col on the grid (row-major index = row*grid+col); grid rows/cols refer to the letterboxed square input.
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
from mass_probe.v2_fair import common as C

G = {}

def work(gi):
    from PIL import Image
    rows = [r for r in G["groups"][gi] if r in G["want"]]
    out = []
    w, h = Image.open(G["rgb"][rows[0]]).size
    for r in rows:
        m01 = C.read_mask_binary(G["mask"][r], expect_hw=(h, w))
        m = C.letterbox_mask(m01, G["side"])[None]
        occ = C.patch_occupancy(m.to(torch.float32), (G["grid"], G["grid"])).flatten(1)[0].reshape(G["grid"], G["grid"]).numpy()
        mx = float(occ.max()); n_hard = int((occ >= C.MATERIAL_OCCUPANCY_THRESHOLD).sum())
        cells = np.argwhere((occ == mx) & (occ > 0))
        out.append((r, n_hard, mx, len(cells), ";".join(f"{int(a)},{int(b)}" for a, b in cells)))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--side", type=int, required=True); ap.add_argument("--grid", type=int, required=True)
    ap.add_argument("--instances", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    t = C.load_task_table("paco_material")
    inst = pd.read_csv(a.instances)
    key = {(int(i), int(j)): r for r, (i, j) in enumerate(zip(t.df.image_id, t.df.ann_id))}
    want = {key[(int(i), int(j))] for i, j in zip(inst.image_id, inst.ann_id)}
    groups = [gi for gi, rows in enumerate(t.groups) if any(r in want for r in rows)]
    G.update(groups=t.groups, rgb=t.df.rgb_abspath.tolist(), mask=t.df.mask_abspath.tolist(), side=a.side, grid=a.grid, want=want)
    with Pool(a.procs) as p:
        res = [x for chunk in p.imap(work, groups, chunksize=10) for x in chunk]
    df = pd.DataFrame(res, columns=["row", "n_hard", "max_cover", "n_tied_cells", "fallback_cells_row_col"]).sort_values("row")
    df.insert(1, "image_id", t.df.image_id.to_numpy()[df.row]); df.insert(2, "ann_id", t.df.ann_id.to_numpy()[df.row])
    df["side"] = a.side; df["grid"] = a.grid
    df.drop(columns=["row"]).to_csv(a.out, index=False)
    print(json.dumps({"n": len(df), "n_with_hard_cells": int((df.n_hard > 0).sum()), "n_zero_cover": int((df.max_cover <= 0).sum()),
                      "n_ties": int((df.n_tied_cells > 1).sum())}))

if __name__ == "__main__":
    main()
