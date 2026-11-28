"""Shared helpers for the material MLP readout: v2 pair context (canonical instance tables point to a read-only copy; nothing under the probe repo features/ is touched) and reading the last-layer store.

Only imports the v2 code of the probe repo (read-only); no file under the repo is modified.
"""
from __future__ import annotations

import json
import os
import pickle
import socket
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", "")))
C_REPO = Path(os.environ.get("PROBE_REPO", ""))
M = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise/H/material_mlp"
FEAT = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise/features"
V2 = C_REPO / "results/v2_fair"
CANON = {ds: Path(os.environ.get("CANON_ROOT", str(ROOT / "canon"))) / f"features/material_pair/{ds}/vitl16/index.parquet"
         for ds in ("abo", "paco")}

from mass_probe.v2_fair import registry
from mass_probe.v2_fair.readout import material as MT
from mass_probe.v2_fair.readout.config import INVALID_UNION_PATH, S2_UU_FOLDS, V2_TASK_DIRS
from mass_probe.v2_fair.readout.invalid_union import load_drop_keys, union_eligibility
from mass_probe.v2_fair.readout.stores import MaterialStore

for _ds, _p in CANON.items():
    MT.MATERIAL_CANON_INDEX[_ds] = str(_p)

ORDER = ["dinov3_vitl16", "qwen25vl_7b_vision",
         "dinov3_vits16", "dinov3_vitb16", "siglip2_base_512", "mae_vitl16", "dinov2_vitl14",
         "siglip2_so400m_naflex", "siglip2_so400m_512", "siglip2_so400m_naflex1024",
         "dinov3_vith16plus", "dinov3_vit7b16"]
DATASETS = ("abo", "paco")
SPLITS = MT.SPLITS


def last_key(model: str) -> str:
    return registry.get_spec(model).positions[-1]


def store_dir(ds: str, model: str) -> Path:
    return FEAT / V2_TASK_DIRS[ds] / model


def features_done(ds: str, model: str) -> bool:
    return (store_dir(ds, model) / last_key(model) / "DONE").is_file()


_BASE_CTX: Dict[str, Any] = {}


def base_context(ds: str):
    """v2 pair context under the global drop set (same as the main v2_fair tables)."""
    if ds not in _BASE_CTX:
        drop, head = load_drop_keys(Path(INVALID_UNION_PATH), ds)
        ctx = MT.build_material_context(ds, mode="v2", drop_keys=drop)
        _BASE_CTX[ds] = (ctx, drop, head)
    return _BASE_CTX[ds]


def model_context(ds: str, model: str, key: Optional[str] = None):
    """Returns (ctx, F_last, key, info). Replicates the "not in the union -> additionally remove own invalid instances" logic of pipeline.run_material_model."""
    ctx, drop, head = base_context(ds)
    key = key or last_key(model)
    st = MaterialStore.open(model, ds, store_dir(ds, model), ctx.canon, allow_partial=True)
    if key not in st.keys:
        raise FileNotFoundError(f"{ds}/{model}: store has no {key} (has {st.keys})")
    own_invalid = np.flatnonzero(~st.valid)
    eligible, why = union_eligibility(model, st.meta or {}, ds)
    kc = ["image_id"] if ds == "abo" else ["image_id", "ann_id"]
    keys = [tuple(x) if len(kc) > 1 else x[0] for x in ctx.canon.loc[own_invalid, kc].itertuples(index=False)]
    keys = [k if ds == "abo" else (int(k[0]), int(k[1])) for k in keys]
    miss = [k for k in keys if k not in drop]
    pair_set_differs = False
    if miss and eligible:
        raise RuntimeError(f"[{ds} {model}] {len(miss)} invalid instances of this model are not in the global drop set: {miss[:3]}")
    if miss:
        pair_set_differs = True
        ctx = MT.build_material_context(ds, mode="v2", drop_keys=set(drop) | set(miss))
    F = st.load(key)
    info = {"key": key, "n_own_invalid": int(own_invalid.size), "union_eligible": bool(eligible),
            "pair_set_differs": pair_set_differs, "n_extra_dropped_own_invalid": len(miss) if pair_set_differs else 0,
            "union_sha256": head["sha256"], "embed_dim": int(F.shape[1])}
    return ctx, F, key, info


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def host() -> str:
    return socket.gethostname()
