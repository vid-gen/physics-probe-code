"""CPU precheck (no model run): for a given input side / cell grid, use the same mask geometry as frozen v2_fair
(letterbox_mask + material_object_weights) to compute, for every PACO instance, the number of hard cells n_hard, the coverage sum,
the max coverage and its tie count; count instances with no hard cell at all and instances with zero coverage,
and compare them with the global drop set (688 entries).
usage: python coverage_precheck.py --side 448 --grid 32 --out <parquet>
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from mass_probe.v2_fair import common as C

ROOT = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", "")))
UNION = Path(os.environ["PROBE_REPO"]) / "data/manifests/material_invalid_union_v2.json"
G = {}

def work(gi):
    rows = G["groups"][gi]
    from PIL import Image
    out = []
    try:
        w, h = Image.open(G["rgb"][rows[0]]).size
    except Exception as e:
        return [(r, False, 0, 0.0, 0.0, 0) for r in rows]
    for r in rows:
        try:
            m01 = C.read_mask_binary(G["mask"][r], expect_hw=(h, w))
            ok = True
        except Exception:
            out.append((r, False, 0, 0.0, 0.0, 0)); continue
        m = C.letterbox_mask(m01, G["side"])[None]
        wts, nh, osum = C.material_object_weights(m, (G["grid"], G["grid"]))
        occ = C.patch_occupancy(m.to(torch.float32), (G["grid"], G["grid"])).flatten(1)[0]
        mx = float(occ.max())
        nmax = int(((occ == occ.max()) & (occ > 0)).sum())
        out.append((r, ok, int(nh[0]), float(osum[0]), mx, nmax))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--side", type=int, required=True); ap.add_argument("--grid", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    t = C.load_task_table("paco_material")
    G.update(groups=t.groups, rgb=t.df.rgb_abspath.tolist(), mask=t.df.mask_abspath.tolist(), side=a.side, grid=a.grid)
    with Pool(a.procs) as p:
        res = [x for chunk in p.imap(work, range(len(t.groups)), chunksize=20) for x in chunk]
    df = pd.DataFrame(res, columns=["row", "ok", "n_hard", "occ_sum", "occ_max", "n_max"]).sort_values("row").reset_index(drop=True)
    df.insert(1, "image_id", t.df.image_id.to_numpy()); df.insert(2, "ann_id", t.df.ann_id.to_numpy())
    u = json.loads(UNION.read_text())["datasets"]["paco"]
    uset = set(map(tuple, u["instances"]))
    df["in_union"] = [(int(i), int(j)) in uset for i, j in zip(df.image_id, df.ann_id)]
    df.to_parquet(a.out, index=False)
    inval = ~(df.ok & (df.n_hard >= 1))
    s = {"side": a.side, "grid": a.grid, "n": len(df), "n_own_invalid": int(inval.sum()),
         "n_own_invalid_not_in_union": int((inval & ~df.in_union).sum()),
         "n_mask_fail": int((~df.ok).sum()), "n_mask_fail_not_in_union": int((~df.ok & ~df.in_union).sum()),
         "n_zero_cover": int((df.ok & (df.occ_sum == 0)).sum()),
         "n_zero_cover_not_in_union": int((df.ok & (df.occ_sum == 0) & ~df.in_union).sum()),
         "fallback_rows_not_in_union_occ_max": df.loc[inval & ~df.in_union & df.ok, "occ_max"].describe().to_dict(),
         "fallback_rows_not_in_union_ties": df.loc[inval & ~df.in_union & df.ok, "n_max"].value_counts().to_dict()}
    print(json.dumps(s, indent=1, default=float))
    Path(a.out).with_suffix(".json").write_text(json.dumps(s, indent=1, default=float))

if __name__ == "__main__":
    main()
