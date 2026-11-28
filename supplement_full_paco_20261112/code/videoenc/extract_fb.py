"""Fallback-switch wrapper around the frozen v2_fair extraction script (${PROBE_REPO}/scripts/v2_fair/00_extract.py, run as is, file unchanged).

usage: python extract_fb.py --fallback {none,max_cover} <original 00_extract.py arguments...>

--fallback none      : no patch at all, identical to running the frozen script directly (the previous procedure, bitwise identical).
--fallback max_cover : wraps common.material_object_weights / material_pool_image in-process only; one forward pass computes two
                       material poolings at once:
    first C columns = original rule (hard 0.5 cells; with 0 hard cells the mean of cells with occ>0 -- the frozen code called as is,
                      bitwise unchanged);
    last C columns  = fallback rule (>=1 hard cell: the same hard cells as the original rule; 0 hard cells: the cell(s) with the highest
                      coverage fraction, ties averaged, zero-coverage cells excluded; all coverage 0: zero vector, stays invalid and is
                      recorded by split_dual.py for review).
    The resulting store has meanpool of shape [N, 2C] ("dual" store) and is then split by split_dual.py into the orig / fbmax standard stores.
Default behaviour of the original functions is unchanged; the n_hard / occ_sum / valid columns are still written by the original rule
(the fallback change of valid is applied and flagged separately in split_dual.py).
Optional (smoke tests only): env var VE_SMOKE_IMAGE_IDS=comma-separated image_id restricts the task table to these whole images
(manifest row order preserved).
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", "")))
FROZEN = Path(os.environ["PROBE_REPO"]) / "scripts/v2_fair/00_extract.py"

argv = sys.argv[1:]
if "--fallback" not in argv:
    raise SystemExit("extract_fb.py: --fallback {none,max_cover} is required")
i = argv.index("--fallback")
mode = argv[i + 1]
del argv[i : i + 2]
if mode not in ("none", "max_cover"):
    raise SystemExit(f"bad --fallback {mode}")

import torch
from mass_probe.v2_fair import common as C

if mode == "max_cover":
    _orig_w = C.material_object_weights
    _orig_pool = C.material_pool_image

    class _Dual(tuple):
        """(w_orig, w_fallback)"""

    def material_object_weights_dual(masks, grid_hw, threshold=C.MATERIAL_OCCUPANCY_THRESHOLD):
        w, n_hard, occ_sum = _orig_w(masks, grid_hw, threshold)
        occ = C.patch_occupancy(masks.to(torch.float32), grid_hw).flatten(1)
        hard = (occ >= threshold).to(torch.float32)
        mx = occ.max(dim=1, keepdim=True).values
        top = ((occ == mx) & (occ > 0)).to(torch.float32)
        w_fb = torch.where((n_hard == 0).unsqueeze(1), top, hard)
        return _Dual((w, w_fb)), n_hard, occ_sum

    def material_pool_image_dual(tokens, w):
        if isinstance(w, _Dual):
            a = _orig_pool(tokens, w[0])
            b = _orig_pool(tokens, w[1])
            return torch.cat([a, b], dim=1)
        return _orig_pool(tokens, w)

    C.material_object_weights = material_object_weights_dual
    C.material_pool_image = material_pool_image_dual
    print("[extract_fb] fallback=max_cover: dual material pooling (orig | max_cover) installed", flush=True)
else:
    print("[extract_fb] fallback=none: frozen 00_extract unchanged", flush=True)

smoke = os.environ.get("VE_SMOKE_IMAGE_IDS", "").strip()
if smoke:
    keep = {int(x) for x in smoke.split(",") if x}
    _orig_ltt = C.load_task_table

    def load_task_table_smoke(task, limit=0):
        t = _orig_ltt(task, limit=0)
        df = t.df[t.df["image_id"].astype(int).isin(keep)].reset_index(drop=True)
        groups = {}
        for j, k in enumerate(df["image_key"].tolist()):
            groups.setdefault(k, []).append(j)
        return C.TaskTable(task=task, df=df, groups=list(groups.values()))

    C.load_task_table = load_task_table_smoke
    print(f"[extract_fb] SMOKE: table restricted to {len(keep)} images", flush=True)

sys.argv = [str(FROZEN)] + argv
runpy.run_path(str(FROZEN), run_name="__main__")
