#!/usr/bin/env python3
"""SSv2 extra rows summary: test metrics of R0 (linear) / R1 (stats MLP) / R3 (attention) for C's SSv2 rows, plus the anchor
comparison of the re-run vjepa21_vitl against the release result (VID section 8: R3 AUROC 0.969).
Writes OUTPUT_ROOT/results/SSv2 extra rows/ssv2_table.csv and summary.txt."""
import os
import csv
import json
from pathlib import Path

T = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
RES = T / "results/ssv2"
REL = Path(os.environ.get("OUTPUT_ROOT", "./outputs")) / "results/ssv2"
ROWS = ["vjepa21_vitl", "dinov3_vitl16_frame", "vggt_1b_frame", "ltx25_22b"]
HEADS = {"R0": "linear", "R1": "stats-MLP", "R3": "attention"}


def read(path):
    d = json.load(open(path))
    te = d["test"]["ensemble"] if "ensemble" in d["test"] else d["test"]
    ci = te["bootstrap_ci"]
    sel = d.get("selection", {})
    return dict(auroc=te["auroc"], auroc_lo=ci["auroc"]["lo"], auroc_hi=ci["auroc"]["hi"],
                bacc=te["balanced_accuracy"], matched_auroc=te["matched_auroc"], f1=te["f1"],
                layer_1based=(sel.get("layer", -1) + 1) if "layer" in sel else None, sigma_index=sel.get("sigma"),
                selection=json.dumps(sel, sort_keys=True))


def main():
    out, lines = [], []
    for row in ROWS:
        for h, name in HEADS.items():
            p = RES / row / f"{h}.json"
            if not p.exists():
                continue
            r = dict(model=row, head=h, readout=name, **read(p))
            out.append(r)
    if out:
        with open(RES / "ssv2_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    lines.append("SSv2 collision, test 400 clips: AUROC [95% CI] / balanced acc / matched-subset AUROC / selected layer (1-based)")
    for r in out:
        lines.append(f"{r['model']:20s} {r['readout']:10s} {r['auroc']:.3f} [{r['auroc_lo']:.3f},{r['auroc_hi']:.3f}]"
                     f"  bacc {r['bacc']:.3f}  matched {r['matched_auroc']:.3f}  layer {r['layer_1based']} sigma {r['sigma_index']}")
    lines.append("")
    lines.append("Anchor vjepa21_vitl (re-run here vs release VID sec. 8):")
    for h, name in HEADS.items():
        a, b = RES / "vjepa21_vitl" / f"{h}.json", REL / "vjepa21_vitl" / f"{h}.json"
        if a.exists() and b.exists():
            x, y = read(a), read(b)
            lines.append(f"  {name:10s} rerun {x['auroc']:.4f} release {y['auroc']:.4f} diff {x['auroc']-y['auroc']:+.4f}"
                         f"  layer {x['layer_1based']} vs {y['layer_1based']}")
    (RES / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
