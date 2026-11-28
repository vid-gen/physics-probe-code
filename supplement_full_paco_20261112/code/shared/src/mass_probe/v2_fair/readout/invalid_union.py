"""Global material drop set: the union of instances judged invalid by any model (on its own grid) plus data
defects; the same set of pairs is removed for all models.

File: data/manifests/material_invalid_union_v2.json (final version); provisional dry runs of the logic on v1 stores
+ smoke stores are written under results/v2_fair/p0/ (with a provisional status) so that temporary versions are not
placed in data/manifests.

JSON structure:
{ "protocol_version": "v2_fair", "status": ..., "created": ...,
  "datasets": { "<ds>": { "key_cols": [...], "n_instances": N,
       "sources": {"<model>": {"store": path, "n_invalid": k}, ...},
       "data_defects": {"mask_prefix_mismatch": n},       # PACO: the 3 mask-prefix errors of v1 scripts/27
       "n_union": u,
       "instances": [ {"image_id": .., ("ann_id": ..,) "invalid_in": [models...], "reasons": [..]} ... ] } } }
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from .config import PROTOCOL_VERSION, UNION_EXCLUDE_DEFAULT, UNION_MIN_SIDE
from .stores import instance_key_cols, ranked_for_task


def union_eligibility(model: str, info: Dict[str, Any], ds: str, min_side: int = UNION_MIN_SIDE) -> Tuple[bool, str]:
    """The global drop set is defined only by ranked material stores whose grid is at the ">= 512 side" level.

    Excluded: spec.extra.exclude_from_invalid_union=True; names in UNION_EXCLUDE_DEFAULT (the naflex-256 material row);
    material ranked=False (sensitivity rows); material input side < min_side. Returns (included, reason)."""
    if info.get("exclude_from_invalid_union") is True:
        return False, "spec.extra.exclude_from_invalid_union=True"
    if model in UNION_EXCLUDE_DEFAULT:
        return False, "UNION_EXCLUDE_DEFAULT (naflex-256 material sensitivity row)"
    if ranked_for_task(info, ds) is False:
        return False, "ranked=False (sensitivity row)"
    side = info.get("input_side")
    try:
        side = int(side)
    except (TypeError, ValueError):
        return True, "no input_side info (included by default)"
    if side < min_side:
        return False, f"material input side {side} < {min_side}"
    return True, f"material input side {side} >= {min_side}"


def build_union(ds: str, canon: pd.DataFrame, sources: Dict[str, Tuple[str, np.ndarray]],
                include_data_defects: bool = True) -> Dict[str, Any]:
    """``sources``: {source name: (store path, valid bool[n_canon])}. Returns the JSON section of this dataset."""
    kc = instance_key_cols(ds)
    n = len(canon)
    reasons: Dict[int, List[str]] = {}
    invalid_in: Dict[int, List[str]] = {}
    src_out: Dict[str, Any] = {}
    for name, (path, valid) in sources.items():
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (n,):
            raise ValueError(f"{ds}/{name}: valid length {valid.shape} != {n}")
        bad = np.flatnonzero(~valid)
        src_out[name] = {"store": str(path), "n_invalid": int(bad.size)}
        for i in bad:
            invalid_in.setdefault(int(i), []).append(name)
            reasons.setdefault(int(i), []).append("model_invalid")
    defects: Dict[str, int] = {}
    if include_data_defects and ds == "paco":
        from .material import v1_paco

        M = v1_paco()
        pref_bad = canon["mask_path"].map(M.mask_prefix).to_numpy() != canon["image_id"].astype(str).to_numpy()
        defects["mask_prefix_mismatch"] = int(pref_bad.sum())
        for i in np.flatnonzero(pref_bad):
            reasons.setdefault(int(i), []).append("data_defect:mask_prefix_mismatch")
            invalid_in.setdefault(int(i), [])
    inst = []
    for i in sorted(reasons):
        rec = {c: (int(canon.at[i, c]) if c == "ann_id" or ds == "paco" else str(canon.at[i, c])) for c in kc}
        rec["feature_row"] = int(i)
        rec["invalid_in"] = sorted(set(invalid_in.get(i, [])))
        rec["reasons"] = sorted(set(reasons[i]))
        inst.append(rec)
    return {"key_cols": kc, "n_instances": int(n), "sources": src_out, "data_defects": defects,
            "n_union": len(inst), "instances": inst}


def write_union(path: Path, per_ds: Dict[str, Dict[str, Any]], status: str, note: str = "",
                extra: Dict[str, Any] = None) -> Dict[str, Any]:
    doc = {"protocol_version": PROTOCOL_VERSION, "status": status, "note": note,
           "created": _dt.datetime.now().isoformat(timespec="seconds"),
           "rule": "union: invalid in any source (an eligible model store judging it invalid on its own validity grid), or a data defect -> dropped; "
                   "pairs containing these instances are removed for all models, and they are also removed from R3 training instances. Source eligibility: see eligibility.",
           **(extra or {}),
           "datasets": per_ds}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


def load_drop_keys(path: Path, ds: str) -> Tuple[Set, Dict[str, Any]]:
    """Read the drop set -> ABO {image_id}, PACO {(image_id, ann_id)}; the second return value = file header info."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    d = doc["datasets"][ds]
    kc = d["key_cols"]
    if kc == ["image_id"]:
        keys = {str(r["image_id"]) for r in d["instances"]}
    else:
        keys = {(int(r["image_id"]), int(r["ann_id"])) for r in d["instances"]}
    head = {k: doc[k] for k in ("protocol_version", "status", "created", "min_hard") if k in doc}
    head.update(n_union=d["n_union"], sources=sorted(d["sources"]), path=str(path), sha256=file_sha256(path))
    return keys, head


def file_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
