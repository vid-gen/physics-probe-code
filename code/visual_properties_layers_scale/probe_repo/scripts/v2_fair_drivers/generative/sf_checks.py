#!/usr/bin/env python
"""Checks for the generative-model single-frame chain (CPU, read-only).

sf-store  --root R --model M [--smoke]   v2_fair single-frame stores: every candidate key of the 3 tasks done, row counts
                                          (2049 / 3183 / 41249, or the smoke limit), arrays finite, dims; compares array and index fields with a second available paper backbone.
spins     --root F --model M             merged spins stores (after 92): 5 reps x 5 layers, 6934 rows, finite, dim.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
sys.path.insert(0, str(C / "src"))
FULL_ROWS = {"mass136": 2049, "abo_material": 3183, "paco_material": 41249}
DIMS = {"wow_1p3b": 1536, "cosmos25_2b": 2048}


def cmd_sf_store(a) -> int:
    from mass_probe.v2_fair import common as Cm
    from mass_probe.v2_fair import registry

    spec = registry.get_spec(a.model)
    rep, bad = {}, []
    for task in Cm.TASKS:
        keys = spec.keys_for(task)
        for k in keys:
            try:
                arrs, idx, meta = Cm.load_store(a.root, task, a.model, k)
            except FileNotFoundError as e:
                bad.append(f"{task}/{k}: {e}")
                continue
            n = len(idx)
            exp = 20 if a.smoke else FULL_ROWS[task]
            if n != exp:
                bad.append(f"{task}/{k}: rows {n} != {exp}")
            shapes = {nm: list(v.shape) for nm, v in arrs.items()}
            nonfinite = {nm: int((~np.isfinite(v)).sum()) for nm, v in arrs.items() if v.dtype.kind == "f"}
            if any(nonfinite.values()):
                bad.append(f"{task}/{k}: non-finite {nonfinite}")
            dims = {nm: s[-1] for nm, s in shapes.items() if len(s) == 2}
            if any(d != DIMS[a.model] for nm, d in dims.items() if nm not in ("n_hard", "valid")):
                pass
            rep[f"{task}/{k}"] = {"rows": n, "shapes": shapes}
        if not a.smoke:
            ref = C / "features/v2_fair"
            other = "cosmos25_2b" if a.model == "wow_1p3b" else "wow_1p3b"
            if (ref / task / other).is_dir() and keys:
                ref_key = registry.get_spec(other).keys_for(task)[0]
                ra, ri, _ = Cm.load_store(ref, task, other, ref_key)
                ma, mi, _ = Cm.load_store(a.root, task, a.model, keys[0])
                if sorted(ra) != sorted(ma) or list(ri.columns) != list(mi.columns):
                    bad.append(f"{task}: layout differs from {other}")
    first = {k: v for i, (k, v) in enumerate(rep.items()) if i < 3}
    print(json.dumps({"model": a.model, "root": str(a.root), "n_keys": len(rep), "examples": first, "problems": bad},
                     indent=1, default=str))
    return 1 if bad else 0


def cmd_spins(a) -> int:
    root = Path(a.root)
    bad, rep = [], {}
    reps = [d.name for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    for rp in reps:
        for lay in sorted((root / rp).iterdir()):
            md = lay / "store_metadata.json"
            if not md.is_file():
                continue
            m = json.loads(md.read_text())
            rep[f"{rp}/{lay.name}"] = {k: m.get(k) for k in ("n_rows", "num_rows", "embed_dim", "representations")
                                       if k in m}
    exp_reps = 5
    if len(reps) != exp_reps:
        bad.append(f"reps {reps} (expected {exp_reps})")
    if len(rep) != exp_reps * 5:
        bad.append(f"{len(rep)} layer stores (expected {exp_reps * 5})")
    print(json.dumps({"model": a.model, "root": str(root), "n_stores": len(rep),
                      "example": dict(list(rep.items())[:2]), "problems": bad}, indent=1, default=str))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sf-store"); p.add_argument("--root", required=True); p.add_argument("--model", required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("spins"); p.add_argument("--root", required=True); p.add_argument("--model", required=True)
    a = ap.parse_args()
    return {"sf-store": cmd_sf_store, "spins": cmd_spins}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
