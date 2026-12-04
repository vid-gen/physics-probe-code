"""Level-1 replay for IntPhys2 (Table 5 IntPhys2 columns, Table 17).

Recomputes AUROC from the released out-of-fold predictions with the released evaluation code
(mass_probe.intphys.readout_v3.metrics), averages over the three repetition seeds, and compares with
the printed paper values and with the stored summaries (per_law.csv / metrics.json).
Run from anywhere:  python replay/events_physion_depth/replay_intphys.py   (CPU, about 1 minute)."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "code/events_physion_depth/intphys/lib"))
from mass_probe.intphys.readout_v3.metrics import evaluate_predictions, evaluate_repeated

PRED = R / "predictions/events_physion_depth/intphys"
MODELS = ["dinov3_vitl16_frame", "vjepa21_vitl", "qwen3vl_8b_vis", "vggt_1b_frame", "ltx25_22b", "cosmos25_2b"]
LAWS = {"OP": "permanence", "PC": "immutability", "STC": "continuity", "NP": "solidity"}
PAPER_T5 = {
    "dinov3_vitl16_frame": [0.492, 0.487, 0.522, 0.518],
    "vjepa21_vitl": [0.707, 0.714, 0.700, 0.547],
    "qwen3vl_8b_vis": [0.504, 0.516, 0.513, 0.540],
    "vggt_1b_frame": [0.503, 0.503, 0.518, 0.549],
    "ltx25_22b": [0.751, 0.749, 0.770, 0.552],
    "cosmos25_2b": [0.747, 0.786, 0.745, 0.585],
}
T17_HEADS = {"Mean linear": "R0", "Stats MLP": "R1", "LSE": "R2-LSE", "Attention": "R3"}
PAPER_T17 = {
    "dinov3_vitl16_frame": [0.511, 0.499, 0.506, 0.504],
    "vjepa21_vitl": [0.564, 0.500, 0.666, 0.596],
    "qwen3vl_8b_vis": [0.510, 0.500, 0.519, 0.603],
    "vggt_1b_frame": [0.505, 0.501, 0.519, 0.523],
    "ltx25_22b": [0.639, 0.505, 0.707, 0.769],
    "cosmos25_2b": [0.621, 0.513, 0.716, 0.757],
}


def status(paper, value):
    if f"{value:.3f}" == f"{paper:.3f}":
        return "exact"
    return "rounding" if abs(value - paper) <= 0.0015 else "mismatch"


def main():
    out = []
    for m in MODELS:
        f = pd.read_csv(PRED / m / "oof_predictions.csv")
        f = f[(f.dataset == "intphys2") & (f.control == "main")]
        stored_law = pd.read_csv(PRED / m / "per_law.csv")
        stored_law = stored_law[(stored_law.dataset == "intphys2") & (stored_law.control == "main") & (stored_law.difficulty == "ALL")]
        metrics = json.load(open(PRED / m / "metrics.json"))
        lse = f[f["head"] == "R2-LSE"]
        for (col, law), paper in zip(LAWS.items(), PAPER_T5[m]):
            per_seed = [evaluate_predictions(z[z.law == law], n_boot=0, device="cpu")["auroc"] for _, z in lse.groupby("seed")]
            value = float(np.mean(per_seed))
            stored = stored_law[(stored_law["head"] == "R2-LSE") & (stored_law.law == law)].auroc.mean()
            out.append(dict(item="Table 5", cell=f"{m} IntPhys2 {col}", n_samples=int((lse.law == law).sum() // 3),
                            metric_paper=paper, metric_replay=round(value, 6), stored_summary=round(float(stored), 6),
                            max_abs_err=round(abs(value - stored), 9), status=status(paper, value)))
        for (col, head), paper in zip(T17_HEADS.items(), PAPER_T17[m]):
            z = f[f["head"] == head][["seed", "clip_id", "label", "logit", "threshold", "quad_id", "group_key"]]
            value = evaluate_repeated(z, n_boot=0, device="cpu")["auroc"]
            stored = metrics["results"][f"intphys2/main/{head}"]["mean"]["auroc"]
            out.append(dict(item="Table 17", cell=f"{m} {col}", n_samples=int(len(z) // 3), metric_paper=paper,
                            metric_replay=round(value, 6), stored_summary=round(float(stored), 6),
                            max_abs_err=round(abs(value - stored), 9), status=status(paper, value)))
    dst = Path(os.environ.get("REPLAY_OUT", Path(__file__).with_name("replay_intphys_cells.csv")))
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    bad = [r for r in out if r["status"] == "mismatch"]
    print(f"{len(out)} cells; mismatches {len(bad)}; max |replay - stored| {max(r['max_abs_err'] for r in out):.2e}")
    for r in bad:
        print("MISMATCH", r)


if __name__ == "__main__":
    main()
