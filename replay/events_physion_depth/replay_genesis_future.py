"""Level-1 replay for the Genesis future-state columns of Table 5 (Disp., Ang., Rot.).

Uses the fixed future readouts released with the intervention material
(readouts/interventions_editors/fixed_future_heads/<model>/<scene>_<seed>_<target>/future_head_predictions_all_rows.npz),
recomputes the test R^2 per grouped split seed and averages the three seeds."""
import csv
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
HEADS = R / "readouts/interventions_editors/fixed_future_heads"
COLS = {"Disp.": ("mass", "future_displacement"), "Ang.": ("rotation", "future_omega"), "Rot.": ("rotation", "future_angle")}
PAPER = {"dinov3_vitl16": [0.535, 0.058, 0.104], "vjepa21_vitl": [0.896, 0.852, 0.906], "qwen3vl_8b_vis": [0.881, 0.471, 0.583],
         "vggt_1b": [0.656, 0.036, 0.061], "ltx25_22b": [0.971, 0.848, 0.909], "cosmos25_2b": [0.962, 0.846, 0.925]}
STORED = {
    "dinov3_vitl16": [0.534700, 0.058499, 0.104060], "vjepa21_vitl": [0.896013, 0.851854, 0.906155],
    "qwen3vl_8b_vis": [0.880941, 0.470823, 0.582987], "vggt_1b": [0.656165, 0.036291, 0.060769],
    "ltx25_22b": [0.971399, 0.848499, 0.909275], "cosmos25_2b": [0.962478, 0.845638, 0.924598]}


def r2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def main():
    out = []
    for m, papers in PAPER.items():
        for (col, (scene, target)), paper, stored in zip(COLS.items(), papers, STORED[m]):
            vals, n = [], 0
            for seed in (91801, 91802, 91803):
                d = np.load(HEADS / m / f"{scene}_{seed}_{target}" / "future_head_predictions_all_rows.npz")
                t = d["split"] == "test"
                vals.append(r2(d["truth"][t], d["prediction"][t]))
                n += int(t.sum())
            value = float(np.mean(vals))
            st = "exact" if f"{value:.3f}" == f"{paper:.3f}" else ("rounding" if abs(value - paper) <= 0.0015 else "mismatch")
            out.append(dict(item="Table 5", cell=f"{m} Genesis {col}", n_samples=n, metric_paper=paper,
                            metric_replay=round(value, 6), stored_summary=stored,
                            max_abs_err=round(abs(value - stored), 7), status=st))
    with open(Path(__file__).with_name("replay_genesis_future_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r["cell"], r["metric_paper"], r["metric_replay"], r["status"], r["max_abs_err"])


if __name__ == "__main__":
    sys.exit(main())
