#!/usr/bin/env python
"""Build the global material drop set (union of instances that an eligible model marks invalid on its own validity grid + data defects).

Sources (combinable):
  --v2-root  features/v2_fair (main) or features/v2_fair_smoke (smoke, first N instances only): <root>/<ds>_material/<model>/<key>/
  --v1-models / --v1-index: v1 material stores (features/material_pair/<ds>/<model>/, demonstration only); --v1-index adds the valid flags of the v1 vitl16 index
Each model's valid = logical AND of the valid flags over the keys of its validity_position (stores.MaterialStore; with --min-hard k use n_hard >= k instead).

Eligibility (invalid_union.union_eligibility): material input side >= --min-side (default 500: includes 504/512/518/1008/1024),
and that are not sensitivity rows marked ranked=False / exclude_from_invalid_union. Ineligible models only have their invalid counts recorded and do not enter the union.
Also records the union size under the "literal >=512" convention (excluding the 504-side models) for reference.

--expect-models: models that should enter the union (comma-separated, or auto = every ranked material model in the registry with side >= min-side).
--status auto: final if every candidate key of every expected model's material store is DONE with complete rows, otherwise provisional (the missing ones are listed in missing_models).
Output: choose a separate file under your run directory with --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mass_probe.v2_fair.paper_models import PROPERTY_MODELS, V1_PROPERTY_MODELS
from mass_probe.v2_fair.readout.config import FEATURES_V2, INVALID_UNION_PATH, UNION_MIN_SIDE, V2_TASK_DIRS
from mass_probe.v2_fair.readout.invalid_union import build_union, union_eligibility, write_union
from mass_probe.v2_fair.readout.material import load_canon
from mass_probe.v2_fair.readout.stores import MaterialStore


def expected_models(ds: str, min_side: int) -> List[str]:
    """Models in the registry that should enter the union (material task, ranked, side >= min_side, not marked exclude_from_invalid_union)."""
    from mass_probe.v2_fair import registry as R
    from mass_probe.v2_fair.readout.stores import flatten_v2_meta

    out = []
    for name in R.list_models():
        sp = R.get_spec(name)
        tasks = (sp.extra or {}).get("tasks") or getattr(sp, "tasks", None) or ("mass136", "abo_material", "paco_material")
        if f"{ds}_material" not in tasks:
            continue
        side = getattr(sp, "material_side", None) or sp.input_side
        info = flatten_v2_meta({"spec": {"extra": dict(sp.extra or {})}, "geometry": {"input_side": side}})
        ok, _ = union_eligibility(name, info, ds, min_side)
        if ok:
            out.append(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="abo,paco")
    ap.add_argument("--v2-root", action="append", default=[], help="may be given multiple times")
    ap.add_argument("--v1-models", default="", help="comma-separated, or all")
    ap.add_argument("--v1-index", action="store_true", help="add the valid flags of the v1 vitl16 index")
    ap.add_argument("--min-hard", type=int, default=None,
                    help="re-judge v2 validity with n_hard>=k (default None = the store's valid column, i.e. n_hard>=1)")
    ap.add_argument("--min-side", type=int, default=UNION_MIN_SIDE, help="minimum material input side of a union source")
    ap.add_argument("--exclude-models", default="", help="additional models to exclude (comma-separated)")
    ap.add_argument("--expect-models", default="", help="comma-separated / auto; used to decide final")
    ap.add_argument("--out", type=Path, required=True, help="destination for the diagnostic mask")
    ap.add_argument("--status", default="auto", help="auto / final / provisional / other custom value")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    release_paths = {
        INVALID_UNION_PATH.resolve(),
        INVALID_UNION_PATH.with_name("material_invalid_union_v2_valid4.json").resolve(),
    }
    if args.out.resolve() in release_paths:
        ap.error("--out points to a released evaluation mask. Choose a file in your run directory.")
    per_ds = {}
    excl = set(filter(None, args.exclude_models.split(",")))
    all_missing: Dict[str, List[str]] = {}
    for ds in args.datasets.split(","):
        canon = load_canon(ds)
        n = len(canon)
        sources, coverage, skipped, side_of = {}, {}, {}, {}
        incomplete: Dict[str, str] = {}
        for root in args.v2_root:
            base = Path(root) / V2_TASK_DIRS[ds]
            if not base.is_dir():
                continue
            for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name in PROPERTY_MODELS):
                try:
                    st = MaterialStore.open(d.name, ds, d, canon, allow_partial=True, min_hard=args.min_hard)
                except FileNotFoundError:
                    continue
                if st.missing_keys or not bool(st.covered.all()):
                    incomplete[d.name] = (f"missing keys {st.missing_keys[:4]}{'...' if len(st.missing_keys) > 4 else ''}"
                                          if st.missing_keys else f"only covers {int(st.covered.sum())}/{n} instances")
                ok, why = union_eligibility(d.name, st.meta or {}, ds, args.min_side)
                if d.name in excl:
                    ok, why = False, "--exclude-models"
                nbad = int((~st.valid[st.covered]).sum())
                if not ok:
                    skipped[d.name] = {"reason": why, "n_invalid_own": nbad, "input_side": st.meta.get("input_side")}
                    continue
                if d.name in incomplete and "smoke" not in Path(root).name:
                    skipped[d.name] = {"reason": f"store incomplete: {incomplete[d.name]}", "n_invalid_own": nbad,
                                       "input_side": st.meta.get("input_side")}
                    continue
                name = f"{d.name}@{Path(root).name}"
                sources[name] = (str(d), st.valid.copy())
                side_of[name] = st.meta.get("input_side")
                coverage[name] = {"n_covered": int(st.covered.sum()), "keys": st.keys, "missing_keys": st.missing_keys,
                                  "input_side": st.meta.get("input_side"), "validity_rule": st.meta.get("valid_rule_er"),
                                  "eligibility": why}
        v1_models = args.v1_models.split(",") if args.v1_models and args.v1_models != "all" else []
        if args.v1_models == "all":
            v1_models = sorted(p.name for p in (REPO / f"features/material_pair/{ds}").iterdir()
                               if p.name in V1_PROPERTY_MODELS and (p / "features.npz").is_file())
        for m in v1_models:
            d = REPO / f"features/material_pair/{ds}/{m}"
            st = MaterialStore.open(m, ds, d, canon)
            sources[f"{m}@v1"] = (str(d), st.valid)
            coverage[f"{m}@v1"] = {"n_covered": int(st.covered.sum())}
        if args.v1_index:
            sources["vitl16_index@v1"] = (str(REPO / f"features/material_pair/{ds}/vitl16/index.parquet"),
                                          canon["valid"].to_numpy(bool))
            coverage["vitl16_index@v1"] = {"n_covered": len(canon)}
        seg = build_union(ds, canon, sources)
        for name, c in coverage.items():
            seg["sources"][name].update(c)
        seg["excluded_models"] = skipped
        lit = {k: v for k, v in sources.items() if side_of.get(k) is None or int(side_of[k]) >= 512}
        seg["alt_literal_ge512"] = {"n_union": build_union(ds, canon, lit)["n_union"],
                                    "excluded_sources": sorted(set(sources) - set(lit))}
        if args.expect_models:
            exp = expected_models(ds, args.min_side) if args.expect_models == "auto" else args.expect_models.split(",")
            have = {k.split("@")[0] for k in sources}
            missing = [m for m in exp if m not in have]
            seg["expected_models"] = exp
            seg["missing_models"] = missing
            all_missing[ds] = missing
        per_ds[ds] = seg
        print(f"[{ds}] sources {len(sources)}; union {seg['n_union']} instances (literal >=512 convention {seg['alt_literal_ge512']['n_union']}); "
              + ", ".join(f"{k.split('@')[0]}:{v['n_invalid']}" for k, v in seg["sources"].items())
              + ("; excluded " + ", ".join("%s(%s)" % (k, v["n_invalid_own"]) for k, v in skipped.items()) if skipped else "")
              + (f"; missing {all_missing.get(ds)}" if all_missing.get(ds) else ""), flush=True)
    status = args.status
    if status == "auto":
        status = "final" if args.expect_models and not any(all_missing.values()) else "provisional"
    write_union(Path(args.out), per_ds, status, args.note,
                extra={"min_hard": int(args.min_hard or 1), "min_side": args.min_side,
                       "eligibility": f"material input side >={args.min_side} and not a sensitivity row (ranked=False / exclude_from_invalid_union)"})
    print(f"wrote {args.out} (status={status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
