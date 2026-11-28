"""Level-1 replay for the SSv2 observed-collision column of Table 5.

Recomputes the test AUROC of the attention readout (R3, three-seed probability ensemble) from the released
per-video predictions with the released numerics (code/events_physion_depth/ssv2/readout/numerics.py), and compares
it with the printed value and the stored result JSON."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "code/events_physion_depth/ssv2/readout"))
from numerics import auroc

PAPER = {"dinov3_vitl16_frame": 0.856, "vjepa21_vitl": 0.969, "qwen3vl_8b_vis": 0.815, "vggt_1b_frame": 0.826,
         "ltx25_22b": 0.904, "cosmos25_2b_post": 0.886}


def main():
    rows = list(csv.DictReader(open(R / "predictions/events_physion_depth/ssv2/ssv2_collision_predictions.csv")))
    out = []
    for m, paper in PAPER.items():
        sel = [r for r in rows if r["model"] == m and r["head"] == "R3" and r["split"] == "test"]
        y = np.array([int(r["y_true"]) for r in sel])
        p = np.array([float(r["ensemble_probability"]) for r in sel])
        value = auroc(y, p)
        stored = json.load(open(R / f"readouts/events_physion_depth/ssv2/{m}/R3_result.json"))["test"]["ensemble"]["auroc"]
        st = "exact" if f"{value:.3f}" == f"{paper:.3f}" else ("rounding" if abs(value - paper) <= 0.0015 else "mismatch")
        out.append(dict(item="Table 5", cell=f"{m} SSv2 Coll.", n_samples=len(sel), metric_paper=paper,
                        metric_replay=round(value, 6), stored_summary=round(stored, 6),
                        max_abs_err=round(abs(value - stored), 9), status=st))
    with open(Path(__file__).with_name("replay_ssv2_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
