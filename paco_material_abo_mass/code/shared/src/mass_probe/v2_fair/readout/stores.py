"""Store adapter layer: unifies v1-layout and v2_fair-layout feature stores into "candidate key -> feature matrix".

The readout code obtains features only through this module; a store format change only requires editing this file.

v2_fair layout (common.py) -- one self-contained directory per key:
  features/v2_fair/<task>/<model>/<key>/{features.npz, index.parquet, meta.json, DONE}
  key = position (noiseless, e.g. "L06") or f"{position}_s{σ:.3f}"; npz representations: mass target_mask/cls/mean,
  material meanpool/cls/mean; per-row statistics valid / n_hard / occ_sum; meta.json has candidate_keys, spec,
  geometry, sample_ids.
v1 layout:
  mass = FeatureStore (store_metadata.json + index.parquet + primary.zarr), a single store or <model>/<position>/ sub-stores;
  material = <model>/features.npz (keys "meanpool_norm_<key>", optional "valid") + index.parquet.
Row alignment: mass by row_id, material by (image_id[, ann_id]) to the canonical instance table (v1 vitl16 index row
order = order of material_pair_<ds>.parquet).
Candidate keys: v2 follows candidate_keys in meta.json (raises if any is missing / incomplete, unless allow_partial);
v1 uses all keys in the store.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import MASS_REP, MATERIAL_FEATURE_PREFIX

V2_MASS_REP = "target_mask"
V2_MATERIAL_REP = "meanpool"

_T_RE = re.compile(r"^(?P<pos>.+?)_t(?P<t>\d+)$")
_S_RE = re.compile(r"^(?P<pos>.+?)_(?:s|sigma)(?P<s>[0-9]*\.?[0-9]+)$")


def parse_key(key: str) -> Tuple[str, float, str]:
    """``key -> (position, noise, noise_unit)``.

    ``L12_t255`` -> (L12, 255, "t"); ``L12_s0.255`` -> (L12, 0.255, "sigma"); noiseless ``L24``/``enc`` -> (L24, 0, "none").
    Noise units are consistent within a model, so the "lower noise first" tie rule is well defined within a model."""
    m = _T_RE.match(key)
    if m:
        return m.group("pos"), float(m.group("t")), "t"
    m = _S_RE.match(key)
    if m:
        return m.group("pos"), float(m.group("s")), "sigma"
    return key, 0.0, "none"


def _natural_key(s: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", s)]


def _read_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_v2_layout(model_dir: Path) -> bool:
    return any((p / "features.npz").is_file() and (p / "meta.json").is_file() for p in Path(model_dir).glob("*"))


def _v2_key_dirs(model_dir: Path) -> Dict[str, Path]:
    return {p.name: p for p in Path(model_dir).iterdir()
            if p.is_dir() and (p / "DONE").is_file() and (p / "features.npz").is_file()}


def flatten_v2_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """v2 key-level meta.json -> model-level info (family / input_side / precision / params / candidate_keys ...)."""
    spec = meta.get("spec") or {}
    extra = spec.get("extra") or {}
    geo = meta.get("geometry") or {}
    out = {
        "protocol_version": meta.get("protocol_version"),
        "candidate_keys": meta.get("candidate_keys"),
        "family": spec.get("family"),
        "input_side": geo.get("input_side", spec.get("input_side")),
        "precision": meta.get("precision", spec.get("precision")),
        "sigma_grid": meta.get("sigma_grid"),
        "geometry": geo,
        "smoke_limit": meta.get("smoke_limit"),
        "sample_ids_sha256": meta.get("sample_ids_sha256"),
    }
    for k in ("params_M", "approx_params_m", "num_parameters_M", "n_params_M"):
        if k in extra:
            out["params_M"] = extra[k]
            break
    for k in ("ranked", "display_name", "note", "validity_position", "tasks", "exclude_from_invalid_union",
              "sensitivity_of", "material_main_row", "ranked_by_task", "role_by_task"):
        if k in extra:
            out[k] = extra[k]
    for part in meta.get("parts") or []:
        if isinstance(part, dict) and part.get("grid_shapes"):
            out["grid_shapes"] = part["grid_shapes"]
            break
    return out


def ranked_for_task(info: Dict[str, Any], task: str) -> Optional[bool]:
    """Ranking role: spec.extra.ranked_by_task[task] takes priority (the spec is shared across tasks), then ranked (bool or {task: bool}).
    task in mass/abo/paco or mass136/abo_material/paco_material. Returns None = unspecified."""
    full = {"mass": "mass136", "abo": "abo_material", "paco": "paco_material"}.get(task, task)
    rbt = info.get("ranked_by_task")
    if isinstance(rbt, dict) and full in rbt:
        return bool(rbt[full])
    r = info.get("ranked")
    if isinstance(r, dict):
        for k in (task, {"mass": "mass136", "abo": "abo_material", "paco": "paco_material"}.get(task, task),
                  "material" if task in ("abo", "paco", "abo_material", "paco_material") else "mass"):
            if k in r:
                return bool(r[k])
        return None
    return None if r is None else bool(r)


def _restrict(keys: List[str], cand: Optional[Sequence[str]], allow_partial: bool) -> Tuple[List[str], List[str]]:
    """Restrict and order the candidate set by candidate_keys; returns (candidates, excluded store keys)."""
    if not cand:
        return keys, []
    cand = [str(k) for k in cand]
    missing = [k for k in cand if k not in keys]
    if missing and not allow_partial:
        raise KeyError(f"candidate keys listed in meta.json are incomplete/missing: {missing}")
    return [k for k in cand if k in keys], [k for k in keys if k not in cand]


@dataclass
class MassStore:
    """All mass candidate keys of one model. ``load(key, row_ids)`` -> float32 [n, D] (in row_ids order)."""

    model: str
    model_dir: Path
    layout: str = "v1"
    representation: str = MASS_REP
    keys: List[str] = field(default_factory=list)
    excluded_keys: List[str] = field(default_factory=list)
    missing_keys: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    row_ids: Optional[np.ndarray] = None
    _where: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(cls, model: str, model_dir: Path, representation: Optional[str] = None,
             allow_partial: bool = False) -> "MassStore":
        model_dir = Path(model_dir)
        if is_v2_layout(model_dir):
            return cls._open_v2(model, model_dir, representation or V2_MASS_REP, allow_partial)
        return cls._open_v1(model, model_dir, representation or MASS_REP)

    @classmethod
    def _open_v2(cls, model, model_dir, rep, allow_partial):
        dirs = _v2_key_dirs(model_dir)
        if not dirs:
            raise FileNotFoundError(f"{model_dir}: no completed (DONE) v2 key store")
        first = _read_json(next(iter(sorted(dirs.values()))) / "meta.json") or {}
        meta = flatten_v2_meta(first)
        all_keys = sorted(dirs, key=_natural_key)
        keys, excluded = _restrict(all_keys, meta.get("candidate_keys"), allow_partial)
        where, ref = {}, None
        for k in keys:
            idx = pd.read_parquet(dirs[k] / "index.parquet")
            rid = idx["row_id"].to_numpy(np.int64)
            if ref is None:
                ref = rid
            elif not np.array_equal(rid, ref):
                raise RuntimeError(f"{model}/{k}: row_id differs from the other keys of the same model")
            kmeta = _read_json(dirs[k] / "meta.json") or {}
            if kmeta.get("protocol_version") != "v2_fair":
                raise RuntimeError(f"{model}/{k}: meta.protocol_version={kmeta.get('protocol_version')!r}")
            where[k] = dirs[k]
        obj = cls(model=model, model_dir=model_dir, layout="v2", representation=rep, keys=keys,
                  excluded_keys=excluded, meta=meta, row_ids=ref)
        obj.missing_keys = [k for k in (meta.get("candidate_keys") or []) if k not in keys]
        obj._where = where
        obj._pos = {int(r): i for i, r in enumerate(ref)}
        return obj

    @classmethod
    def _open_v1(cls, model, model_dir, rep):
        from mass_probe.features.feature_store import FeatureStore

        if (model_dir / "store_metadata.json").is_file():
            sub_dirs = [model_dir]
        else:
            order: List[str] = []
            idx = _read_json(model_dir / "diffusion_store_index.json")
            if idx and idx.get("positions"):
                order = [str(p) for p in idx["positions"]]
            found = sorted((p.name for p in model_dir.iterdir() if (p / "store_metadata.json").is_file()),
                           key=_natural_key)
            order = [p for p in order if p in found] + [p for p in found if p not in order]
            sub_dirs = [model_dir / p for p in order]
        if not sub_dirs:
            raise FileNotFoundError(f"{model_dir}: no FeatureStore (store_metadata.json)")
        where: Dict[str, Tuple[Any, str]] = {}
        keys: List[str] = []
        ref = None
        for d in sub_dirs:
            st = FeatureStore(d)
            al = st.check_alignment()
            if not al["ok"]:
                raise RuntimeError(f"{d}: store alignment check failed {al}")
            if rep not in st.representations:
                raise KeyError(f"{d}: no representation {rep!r} (available: {st.representations})")
            rid = np.asarray(st.index["row_id"], dtype=np.int64)
            if ref is None:
                ref = rid
            elif not np.array_equal(rid, ref):
                raise RuntimeError(f"{d}: sub-store row_id differs from the other sub-stores of the same model")
            for layer in st.layer_names:
                if layer in where:
                    raise RuntimeError(f"{model}: key {layer!r} appears in several sub-stores")
                where[layer] = (st, layer)
                keys.append(layer)
        obj = cls(model=model, model_dir=model_dir, layout="v1", representation=rep, keys=keys, row_ids=ref)
        obj._where = where
        return obj

    def load(self, key: str, row_ids: Sequence[int]) -> np.ndarray:
        if self.layout == "v1":
            st, layer = self._where[key]
            return st.load(layer, self.representation, np.asarray(row_ids, dtype=np.int64))
        z = np.load(self._where[key] / "features.npz", allow_pickle=False)
        pos = np.asarray([self._pos[int(r)] for r in row_ids], dtype=np.int64)
        return np.asarray(z[self.representation], dtype=np.float32)[pos]

    def store_path(self, key: str) -> str:
        return str(self._where[key][0].path) if self.layout == "v1" else str(self._where[key])

    def embed_dim(self, key: str) -> int:
        if self.layout == "v1":
            return int(self._where[key][0].embed_dim)
        z = np.load(self._where[key] / "features.npz", allow_pickle=False)
        return int(z[self.representation].shape[1])

    def store_metadata(self, key: str) -> Dict[str, Any]:
        if self.layout == "v1":
            return dict(self._where[key][0].metadata)
        return _read_json(self._where[key] / "meta.json") or {}


def instance_key_cols(ds: str) -> List[str]:
    return ["image_id"] if ds == "abo" else ["image_id", "ann_id"]


def _align(idx: pd.DataFrame, canon_keys: pd.DataFrame, kc: List[str], allow_partial: bool, where: str):
    """store rows -> canonical rows: returns perm (canonical row i = store row perm[i]; -1 = not covered by the store) or None (same order)."""
    if len(idx) == len(canon_keys) and idx[kc].reset_index(drop=True).equals(canon_keys):
        return None
    pos = idx[kc].reset_index(drop=True).reset_index().rename(columns={"index": "_src"})
    for c in kc:
        pos[c] = pos[c].astype(canon_keys[c].dtype)
    mg = canon_keys.merge(pos, on=kc, how="left")
    miss = int(mg["_src"].isna().sum())
    if miss and not allow_partial:
        raise KeyError(f"{where}: {miss} instances of the canonical instance table are missing from the store")
    return mg["_src"].fillna(-1).to_numpy(np.int64)


@dataclass
class MaterialStore:
    """All candidate keys of one model on one material dataset; ``load(key)`` -> float32 [n_canon, D] (canonical row
    order; uncovered rows = nan).

    ``valid``: bool [n_canon], whether the instance is valid on this model's grid: if spec.extra.validity_position is
    given, the logical AND over the keys at that position only (stride-16 grid, = v1 VALIDITY_POSITION), otherwise the
    logical AND over all keys; uncovered rows are True;
    ``covered``: bool [n_canon], whether the store contains the instance (all True for full stores; only the first N
    for smoke stores)."""

    model: str
    ds: str
    model_dir: Path
    layout: str = "v1"
    keys: List[str] = field(default_factory=list)
    excluded_keys: List[str] = field(default_factory=list)
    missing_keys: List[str] = field(default_factory=list)
    valid: Optional[np.ndarray] = None
    covered: Optional[np.ndarray] = None
    n_hard: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    _where: Dict[str, Tuple[Path, Optional[np.ndarray], str]] = field(default_factory=dict)
    n_canon: int = 0

    @classmethod
    def open(cls, model: str, ds: str, model_dir: Path, canon_index: pd.DataFrame,
             allow_partial: bool = False, min_hard: Optional[int] = None) -> "MaterialStore":
        """``min_hard``: None = use the store's valid column (v2 = n_hard >= 1); integer k = re-judge with n_hard >= k (the >= 4 sensitivity analysis)."""
        model_dir = Path(model_dir)
        kc = instance_key_cols(ds)
        canon_keys = canon_index[kc].reset_index(drop=True)
        n = len(canon_keys)
        where: Dict[str, Tuple[Path, Optional[np.ndarray], str]] = {}
        valid = np.ones(n, dtype=bool)
        covered = np.ones(n, dtype=bool)
        n_hard = None
        if is_v2_layout(model_dir):
            layout = "v2"
            dirs = _v2_key_dirs(model_dir)
            if not dirs:
                raise FileNotFoundError(f"{model_dir}: no completed (DONE) v2 key store")
            meta = flatten_v2_meta(_read_json(next(iter(sorted(dirs.values()))) / "meta.json") or {})
            keys, excluded = _restrict(sorted(dirs, key=_natural_key), meta.get("candidate_keys"), allow_partial)
            vpos = meta.get("validity_position")
            vp_keys = [k for k in keys if parse_key(k)[0] == vpos] if vpos else []
            valid_keys = vp_keys or keys
            per_key_invalid: Dict[str, int] = {}
            for k in keys:
                f = dirs[k] / "features.npz"
                idx = pd.read_parquet(dirs[k] / "index.parquet")
                perm = _align(idx, canon_keys, kc, allow_partial, str(f))
                z = np.load(f, allow_pickle=False)
                v = np.asarray(z["valid"], dtype=bool)
                nh = np.asarray(z["n_hard"]) if "n_hard" in z.files else None
                if min_hard is not None:
                    if nh is None:
                        raise KeyError(f"{f}: no n_hard, cannot re-judge valid with min_hard={min_hard}")
                    v = np.asarray(nh, np.int64) >= int(min_hard)
                if perm is not None:
                    cov = perm >= 0
                    covered &= cov
                    vv = np.ones(n, dtype=bool)
                    vv[cov] = v[perm[cov]]
                    v = vv
                    if nh is not None:
                        nn = np.full(n, -1, dtype=np.int64)
                        nn[cov] = nh[perm[cov]]
                        nh = nn
                per_key_invalid[k] = int((~v).sum())
                if k in valid_keys:
                    valid &= v
                    n_hard = nh if n_hard is None else np.minimum(n_hard, nh) if nh is not None else n_hard
                where[k] = (f, perm, V2_MATERIAL_REP)
            missing = [k for k in (meta.get("candidate_keys") or []) if k not in keys]
            meta["valid_rule_er"] = ((f"valid = AND over keys at validity_position={vpos}" if vp_keys
                                      else "valid = AND over all candidate keys")
                                     + ("; store valid column" if min_hard is None else f"; n_hard >= {min_hard}"))
            meta["min_hard"] = min_hard
            meta["n_invalid_per_key"] = per_key_invalid
        else:
            layout = "v1"
            npzs = [model_dir / "features.npz"] if (model_dir / "features.npz").is_file() else sorted(
                model_dir.glob("*/features.npz"), key=lambda p: _natural_key(p.parent.name))
            if not npzs:
                raise FileNotFoundError(f"{model_dir}: no features.npz")
            keys = []
            for f in npzs:
                idx = pd.read_parquet(f.parent / "index.parquet").reset_index(drop=True)
                perm = _align(idx, canon_keys, kc, allow_partial, str(f))
                z = np.load(f)
                v = np.asarray(z["valid"], dtype=bool) if "valid" in z.files else idx["valid"].to_numpy(bool)
                if perm is not None:
                    cov = perm >= 0
                    covered &= cov
                    vv = np.ones(n, dtype=bool)
                    vv[cov] = v[perm[cov]]
                    v = vv
                valid &= v
                for name in z.files:
                    if name.startswith(MATERIAL_FEATURE_PREFIX):
                        key = name[len(MATERIAL_FEATURE_PREFIX):]
                        if key in where:
                            raise RuntimeError(f"{model}/{ds}: key {key!r} appears in several npz files")
                        where[key] = (f, perm, name)
                        keys.append(key)
            meta = _read_json(npzs[0].parent / "meta.json") or {}
            excluded, missing = [], []
        obj = cls(model=model, ds=ds, model_dir=model_dir, layout=layout, keys=keys, excluded_keys=excluded,
                  missing_keys=missing, valid=valid, covered=covered, n_hard=n_hard, meta=meta, n_canon=n)
        obj._where = where
        return obj

    def load(self, key: str) -> np.ndarray:
        f, perm, name = self._where[key]
        F = np.asarray(np.load(f, allow_pickle=False)[name], dtype=np.float32)
        if perm is None:
            return F
        out = np.full((perm.size, F.shape[1]), np.nan, dtype=np.float32)
        ok = perm >= 0
        out[ok] = F[perm[ok]]
        return out

    def store_meta(self) -> Dict[str, Any]:
        return dict(self.meta)
