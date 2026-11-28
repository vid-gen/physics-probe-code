"""Copy the material MLP (R4) heads that m2_mlp.py already saved during the original run (weights of the selected
combo, 3 seeds, per split, every evaluated key) into T/results/<item>/heads/material_mlp/<ds>/<model>/<key>/<split>/."""
import os
import json, shutil
from pathlib import Path
T = Path(os.path.join(os.environ.get("OUTPUT_ROOT", ""), "paper_runs_20261105"))
SRC = T / "results/single_image_material_mlp"
ITEM = {"ltx25_22b": "mlp_vs_ridge_mass", "vggt_1b": "mlp_vs_ridge_mass", "cosmos25_2b": "mlp_vs_ridge_mass"}
n, missing = 0, []
for unit in sorted(SRC.glob("*/*/*/*/DONE")):
    d = unit.parent
    ds, model, key, split = d.parts[-4:]
    dst = T / "results" / ITEM.get(model, "video_encoders_single_image") / "heads/material_mlp" / ds / model / key / split
    w = sorted((d / "weights").glob("*.pt"))
    if len(w) != 3:
        missing.append(str(d)); continue
    dst.mkdir(parents=True, exist_ok=True)
    for f in w + [d / "unit.json", d / "hyperparams.csv"]:
        shutil.copy2(f, dst / f.name)
    n += 1
print(json.dumps({"units_copied": n, "units_missing_weights": missing}))
