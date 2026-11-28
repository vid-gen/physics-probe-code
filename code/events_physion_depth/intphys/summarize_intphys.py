#!/usr/bin/env python3
"""Summary of the IntPhys v3 readouts (six main models, random-init controls, additional rows).

Table number = metrics.json results['intphys2/main/<head>']['mean']['auroc'] (3-seed out-of-fold mean).
Anchors (earlier released numbers): LTX 0.707, V-JEPA2.1-L 0.666, Cosmos post-trained 0.716,
DINOv3-L 0.506, Qwen3-VL-8B 0.519, VGGT 0.519.
Writes OUTPUT_ROOT/results/<item>/intphys_v3_table.csv and prints a compact table."""
import csv
import json
import sys
from pathlib import Path

import os
T = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
V = T / "intphys_vroot/diffusion_encoder/results/intphys_v3"
REL = Path(os.environ.get("INTPHYS_REFERENCE_RESULTS", str(V)))
HEADS = ["R0", "R1", "R2-LSE", "R2-topk", "R2b", "R3"]
ANCHOR = {"ltx25_22b": 0.707, "vjepa21_vitl": 0.666, "cosmos25_2b": 0.716, "dinov3_vitl16_frame": 0.506,
          "qwen3vl_8b_vis": 0.519, "vggt_1b_frame": 0.519}
ITEM = {"main_models": ["dinov3_vitl16_frame", "vjepa21_vitl", "qwen3vl_8b_vis", "vggt_1b_frame", "ltx25_22b", "cosmos25_2b"],
        "random_init": ["dinov3_vitl16_frame_randinit", "vjepa21_vitl_randinit", "vggt_1b_frame_randinit"],
        "extra_rows": ["mae_vitl16_frame", "siglip2_base_512_frame", "siglip2_so400m_512_frame", "siglip2_so400m_naflex_frame",
                 "qwen25vl_7b_vision_frame", "flux_schnell_frame"]}


def row_numbers(d):
    m = json.load(open(d / "metrics.json"))
    out = {"status": m.get("status")}
    for ds in ("intphys2", "intphys_dev"):
        for h in HEADS:
            r = m["results"].get(f"{ds}/main/{h}")
            if r:
                out[f"{ds}_{h}"] = r["mean"]["auroc"]
                if ds == "intphys2" and h == "R2-LSE":
                    out["intphys2_R2-LSE_pair_acc"] = r["mean"]["pair_accuracy"]
                    out["intphys2_R2-LSE_seeds"] = "/".join(f"{r['per_seed'][s]['auroc']:.3f}" for s in sorted(r["per_seed"]))
    return out


def main():
    for item, rows in ITEM.items():
        recs = []
        for row in rows:
            d = V / row
            if not (d / "metrics.json").exists():
                continue
            r = dict(row=row, **row_numbers(d))
            if row in ANCHOR:
                r["anchor_main"] = ANCHOR[row]
                r["diff_vs_anchor"] = r.get("intphys2_R2-LSE", float("nan")) - ANCHOR[row]
            if row.endswith("_randinit") and (V / row.removesuffix("_randinit") / "metrics.json").exists():
                r["pretrained_main"] = row_numbers(V / row.removesuffix("_randinit")).get("intphys2_R2-LSE")
            if (REL / row / "metrics.json").exists():
                r["release_main"] = row_numbers(REL / row).get("intphys2_R2-LSE")
            recs.append(r)
        if not recs:
            continue
        keys = sorted({k for r in recs for k in r}, key=lambda k: (k != "row", k))
        (T / "results" / item).mkdir(parents=True, exist_ok=True)
        with open(T / "results" / item / "intphys_v3_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(recs)
        print(f"== {item}")
        for r in recs:
            print(f"  {r['row']:30s} main(R2-LSE) {r.get('intphys2_R2-LSE', float('nan')):.3f} "
                  f"R0 {r.get('intphys2_R0', float('nan')):.3f} R3 {r.get('intphys2_R3', float('nan')):.3f} "
                  f"dev {r.get('intphys_dev_R2-LSE', float('nan')):.3f}"
                  + (f"  anchor {r['anchor_main']:.3f} diff {r['diff_vs_anchor']:+.3f}" if "anchor_main" in r else "")
                  + (f"  pretrained {r['pretrained_main']:.3f}" if r.get("pretrained_main") else ""))


if __name__ == "__main__":
    sys.exit(main())
