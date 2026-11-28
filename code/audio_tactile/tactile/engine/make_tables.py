"""Write engine/tables/grid_GS0.csv (gate) and engine/tables/grid_S1.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "engine" / "tables"
SPARSH = ["sparsh-dino-base", "sparsh-dino-small", "sparsh-dinov2-base", "sparsh-mae-base",
          "sparsh-ijepa-base", "sparsh-vjepa-base"]
MAIN_IN = {m: ("video4" if m == "sparsh-vjepa-base" else "inmain") for m in SPARSH}
RAW_IN = {m: ("video4raw" if m == "sparsh-vjepa-base" else "inraw") for m in SPARSH}
ALL3 = "P0;P1supcon;P1pair"


def row(enc, pool, model, inp, layer, group, note="", env="touch_probe", seeds="0;1;2",
        methods=ALL3):
    return {"config": f"{model}__{inp}__{pool}__L{layer}", "enc": enc, "pool": pool,
            "model": model, "input": inp, "layer": layer, "feature_file": "",
            "ready_marker": "", "env": env, "methods": methods, "split_seeds": seeds,
            "group": group, "note": note}


def s1_rows():
    rows = []
    for m in SPARSH:
        rows.append(row(m, "patch_mean", m, MAIN_IN[m], 12, "main"))
    for m in ("sparsh-dino-base", "sparsh-dino-small", "sparsh-dinov2-base"):
        rows.append(row(m, "register", m, "inmain", 12, "register"))
    for v in ("inofficial", "indiff", "inofficialrot"):
        for p in ("patch_mean", "cls", "head"):
            rows.append(row(f"tvl-vitb-{v}", p, "tvl-vitb", v, 12, "tvl", env="touch_tvl"))
    for m in SPARSH:
        for k in (3, 6, 9):
            rows.append(row(f"{m}-L{k}", "patch_mean", m, MAIN_IN[m], k, "layers",
                            note="vjepa: block output" if "vjepa" in m else ""))
    for k in (3, 6, 9):
        rows.append(row(f"tvl-vitb-inofficial-L{k}", "patch_mean", "tvl-vitb", "inofficial", k,
                        "layers", env="touch_tvl"))
    for m in SPARSH:
        rows.append(row(f"{m}-inraw", "patch_mean", m, RAW_IN[m], 12, "inraw",
                        note="[raw(k)/255, raw(k-2)/255]" if "vjepa" not in m
                        else "raw 4-frame clip [k,k-2,k-4,k-6]"))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extra").mkdir(exist_ok=True)
    gs0 = [row("sparsh-dino-base", "patch_mean", "sparsh-dino-base", "inmain", 12, "GS0",
               seeds="0"),
           row("sparsh-mae-base", "patch_mean", "sparsh-mae-base", "inmain", 12, "GS0",
               seeds="0"),
           row("tvl-vitb-inofficial", "patch_mean", "tvl-vitb", "inofficial", 12, "GS0",
               env="touch_tvl", seeds="0")]
    pd.DataFrame(gs0).to_csv(OUT / "grid_GS0.csv", index=False)
    s1 = pd.DataFrame(s1_rows())
    s1.to_csv(OUT / "grid_S1.csv", index=False)
    n_units = sum(len(r.methods.split(";")) * len(r.split_seeds.split(";"))
                  for r in s1.itertuples())
    print(f"GS0 {len(gs0)} rows; S1 {len(s1)} rows, {n_units} eval units, "
          f"{s1.groupby(['model', 'input']).ngroups} extraction units")


if __name__ == "__main__":
    main()
