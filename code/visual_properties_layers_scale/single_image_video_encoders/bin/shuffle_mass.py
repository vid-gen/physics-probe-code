"""shuffled_label_control control task (ABO mass136): the frozen v2_fair ridge pipeline (readout.pipeline.run_mass_model, same key
selection on val, same alpha grid, same LOCO folds) run with the log2-mass labels randomly permuted across all valid
images (seeded).  Every image keeps its features; only the image->label mapping is destroyed, so test MAE measures
what the probe achieves without any real feature-label relation (compare to the constant baseline and the real row).
LOCO only on the selected key (loco_all_keys=False).
usage: python shuffle_mass.py --models a,b --seeds 0,1,2,3,4"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(os.environ.get("DATA_ROOT", "")); T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
sys.path.insert(0, str(Path(os.environ.get("PROBE_REPO", "")) / "src")); os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
import numpy as np
from mass_probe.v2_fair.readout.config import MASS_LABEL
from mass_probe.v2_fair.readout.mass import build_mass_context
from mass_probe.v2_fair.readout.pipeline import run_mass_model

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--features-root", default=str(T / "features"))
ap.add_argument("--out-root", default=str(T / "results/single_image_shuffle_mass"))
a = ap.parse_args()
for s in [int(x) for x in a.seeds.split(",")]:
    ctx = build_mass_context()
    y = ctx.valid[MASS_LABEL].to_numpy().copy()
    perm = np.random.default_rng(1000 + s).permutation(len(y))
    ctx.valid[MASS_LABEL] = y[perm]
    out = Path(a.out_root) / f"seed{s}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "perm.npy").exists() or np.save(out / "perm.npy", perm)
    for m in a.models.split(","):
        run_mass_model(m, Path(a.features_root) / "mass136" / m, out, ctx, device="cuda", loco_all_keys=False,
                       emit=lambda msg: print(f"[seed{s}] {msg}", flush=True))
