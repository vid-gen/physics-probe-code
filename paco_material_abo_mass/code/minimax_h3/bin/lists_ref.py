"""Instance and pair lists actually used on PACO material by the main-board models such as DINOv3 / MAE (reference, CPU).
Rebuilds the context with the frozen build_material_context(paco, v2, shared drop set 688) and writes the lists + sha256;
then checks, for every main-board model result directory, that the test pairs in predictions.parquet are identical to
this context pair by pair and that summary.json did not drop extra instances.
usage: python lists_ref.py --out <dir>"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

RUN = Path(os.environ["OUTPUT_ROOT"])
REPO = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))
import pandas as pd

import mass_probe.v2_fair.readout.config as CFG

CANON = RUN / "h3/canon/paco_vitl16_index.parquet"
CFG.MATERIAL_CANON_INDEX["paco"] = str(CANON)
from mass_probe.v2_fair.readout import material as MT
from mass_probe.v2_fair.readout.invalid_union import load_drop_keys
from lists_common import _sha_lines, dump_lists

MODELS = ["dinov3_vitl16", "mae_vitl16", "dinov3_vits16", "dinov3_vitb16", "dinov3_vith16plus", "dinov3_vit7b16",
          "dinov2_vitl14", "wan21_1p3b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--union", default=str(REPO / "data/manifests/material_invalid_union_v2.json"))
    ap.add_argument("--results", default=str(REPO / "results/v2_fair"))
    a = ap.parse_args()
    out = Path(a.out)
    drop, head = load_drop_keys(Path(a.union), "paco")
    ctx = MT.build_material_context("paco", mode="v2", drop_keys=drop)
    dump_lists(ctx, out, drop_keys=drop)
    info = json.loads((out / "lists_sha256.json").read_text())
    info["union_sha256"] = head["sha256"]
    info["n_canon"] = len(ctx.canon)
    info["n_canon_minus_union"] = len(ctx.canon) - len(drop)
    can = ctx.canon
    sid = [f"{int(i)}_{int(x)}" for i, x in zip(can["image_id"], can["ann_id"])]
    ref = []
    for sp, sd in ctx.splits.items():
        for t in sd.tests:
            if t.group != "all":
                continue
            for a_, b_, y in zip(t.ia, t.ib, t.y):
                ref.append(f"{sp}\t{sid[a_]}\t{sid[b_]}\t{int(y)}\t{t.kind}")
    info["pred_style_test_sha256"] = _sha_lines(ref)
    (out / "prediction_test_pairs.tsv").write_text("\n".join(sorted(ref)) + "\n")
    info["n_pred_style_test"] = len(ref)
    per = {}
    for m in MODELS:
        d = Path(a.results) / "material/paco" / m
        p = pd.read_parquet(d / "predictions.parquet", columns=["split_name", "image_id_a", "ann_id_a", "image_id_b",
                                                                 "ann_id_b", "label", "test_kind", "readout"])
        p = p[p.readout == "R3"]
        lines = [f"{s}\t{int(ia)}_{int(aa)}\t{int(ib)}_{int(ab)}\t{int(y)}\t{k}" for s, ia, aa, ib, ab, y, k in
                 p[["split_name", "image_id_a", "ann_id_a", "image_id_b", "ann_id_b", "label", "test_kind"]].itertuples(index=False)]
        sm = json.loads((d / "summary.json").read_text())
        per[m] = {"n_test_pred": len(lines), "test_sha256": _sha_lines(lines),
                  "equal_ctx": sorted(lines) == sorted(ref),
                  "pair_set_differs": sm.get("pair_set_differs"), "n_extra": sm.get("n_extra_dropped_own_invalid"),
                  "n_pairs": [sm.get("n_pairs_S1"), sm.get("n_pairs_S2uu"), sm.get("n_pairs_S3")]}
    info["models"] = per
    (out / "lists_sha256.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
