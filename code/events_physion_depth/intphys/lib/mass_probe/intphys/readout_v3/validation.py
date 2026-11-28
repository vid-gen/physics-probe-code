"""Streaming validation of pooled IntPhys feature archives (no torch import)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def safe_name(value: str) -> str:
    if not SAFE_NAME.fullmatch(value):
        raise ValueError(f"unsafe row/clip name: {value!r}")
    return value


def manifest_ids(path: str | Path, expected_train: int = 1372) -> tuple[list[str], list[str]]:
    with Path(path).open(newline="") as f:
        records = list(csv.DictReader(f))
    if not records or "in_train" not in records[0]:
        raise ValueError("manifest requires explicit in_train")
    train, debug, seen = [], [], set()
    for rec in records:
        cid = safe_name(rec["clip_id"])
        if cid in seen:
            raise ValueError(f"duplicate manifest clip: {cid}")
        seen.add(cid)
        flag = rec["in_train"].strip().lower()
        if flag not in {"1", "true", "yes", "0", "false", "no"}:
            raise ValueError(f"invalid in_train for {cid}: {flag!r}")
        is_debug = rec.get("subset", "").lower() == "debug"
        if flag in {"1", "true", "yes"}:
            if is_debug:
                raise ValueError(f"Debug cannot be in_train: {cid}")
            train.append(cid)
        elif is_debug:
            debug.append(cid)
        else:
            raise ValueError(f"non-Debug excluded clip: {cid}")
    if len(train) != expected_train:
        raise ValueError(f"manifest training count {len(train)} != {expected_train}")
    return train, debug


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"unsupported NPY version {version}")
    if dtype.hasobject:
        raise ValueError("object/pickle arrays are forbidden")
    return tuple(shape), dtype


def _scan_member(archive, name, chunk_bytes):
    with archive.open(name + ".npy") as f:
        shape, dtype = _header(f)
        if dtype.kind not in "fiu" or dtype.itemsize <= 0:
            raise ValueError(f"{name}: expected numeric array, got {dtype}")
        count = int(np.prod(shape, dtype=object))
        if count < 0 or any(x < 0 for x in shape):
            raise ValueError(f"{name}: negative array dimension")
        remaining = count * dtype.itemsize
        step = max(dtype.itemsize, chunk_bytes // dtype.itemsize * dtype.itemsize)
        while remaining:
            raw = f.read(min(remaining, step))
            if not raw or len(raw) % dtype.itemsize:
                raise ValueError(f"{name}: truncated array")
            if not np.isfinite(np.frombuffer(raw, dtype=dtype)).all():
                raise ValueError(f"{name}: non-numeric or NaN/Inf")
            remaining -= len(raw)
        if f.read(1):
            raise ValueError(f"{name}: trailing bytes")
    return shape, dtype


def check_clip(path: str | Path, row: str, chunk_mb: int = 16) -> dict:
    """Scan each numeric member in bounded chunks; never materialize a feature tensor."""
    if not 1 <= chunk_mb <= 64:
        raise ValueError("chunk_mb must be 1..64")
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate ZIP members")
        if any(not n.endswith(".npy") or "/" in n for n in names):
            raise ValueError("unexpected archive member")
        required = {"feat_global.npy", "feat_grid4.npy", "meta_json.npy"}
        if not required <= set(names):
            raise ValueError(f"missing keys: {sorted(required - set(names))}")
        if archive.getinfo("meta_json.npy").file_size > 2 * 1024**2:
            raise ValueError("meta_json exceeds 2 MiB")
        meta_array = np.load(io.BytesIO(archive.read("meta_json.npy")), allow_pickle=False)
        if meta_array.shape != () or meta_array.dtype.kind not in "US":
            raise ValueError("meta_json must be a scalar JSON string")
        meta = json.loads(str(meta_array.item()))
        shape, dtype = _scan_member(archive, "feat_global", chunk_mb * 1024**2)
        grid, gdtype = _scan_member(archive, "feat_grid4", chunk_mb * 1024**2)
        if len(shape) != 4 or min(shape) <= 0:
            raise ValueError(f"feat_global must be positive (L,S,T,D): {shape}")
        l, s, t, d = shape
        if grid != (l, s, t, 16, d):
            raise ValueError(f"feat_grid4 shape {grid} disagrees with global {shape}/16 cells")
        if dtype != np.dtype("float16") or gdtype != np.dtype("float16"):
            raise ValueError(f"features must be float16: {dtype}/{gdtype}")
        for key, size in (("layers", l), ("sigmas", s)):
            if not isinstance(meta.get(key), list) or len(meta[key]) != size:
                raise ValueError(f"meta {key} disagrees with shape")
        if meta.get("T'", meta.get("T_prime", meta.get("latent_frames"))) != t:
            raise ValueError("meta T' disagrees with shape")
        if meta.get("dtype") not in {"float16", "fp16"}:
            raise ValueError("meta dtype must declare float16")
        pool = meta.get("pooling_version", meta.get("pool_version"))
        if not isinstance(pool, str) or not pool:
            raise ValueError("missing metadata pooling_version/pool_version")
        for key in ("resolution", "source_indices"):
            if key not in meta or not meta[key]:
                raise ValueError(f"missing metadata {key}")
        resolution = meta["resolution"]
        if not isinstance(resolution, (list, tuple)) or len(resolution) != 2 or any(not isinstance(x, int) or x <= 0 for x in resolution):
            raise ValueError("resolution must have two positive integers")
        if not isinstance(meta["source_indices"], list) or any(not isinstance(x, int) or x < 0 for x in meta["source_indices"]):
            raise ValueError("invalid source_indices")
        if meta.get("model_id", meta.get("row")) != row:
            raise ValueError("metadata model_id/row mismatch")
        if "clip_id" in meta and meta["clip_id"] != path.stem:
            raise ValueError("metadata clip_id mismatch")
        digest = meta.get("protocol_hash")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{12}", digest):
            raise ValueError("protocol_hash must be 12 lowercase SHA1 hex digits")
        if "protocol" in meta:
            protocol = dict(meta["protocol"])
            embedded_hash = protocol.pop("protocol_hash", digest)
            if embedded_hash != digest:
                raise ValueError("embedded protocol_hash mismatch")
            actual = hashlib.sha1(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
            if actual != digest:
                raise ValueError("protocol_hash disagrees with embedded protocol")
            for key in ("layers", "sigmas", "resolution", "pooling_version", "pool_version", "dtype", "T'", "T_prime"):
                if key in meta["protocol"] and meta["protocol"][key] != meta.get(key):
                    raise ValueError(f"embedded protocol {key} mismatch")
        for name in names:
            if name not in required:
                extra_shape, extra_dtype = _scan_member(archive, name[:-4], chunk_mb * 1024**2)
                if name == "surprise.npy" and (len(extra_shape) != 3 or extra_shape[0] != s or extra_shape[2] != t or extra_dtype != np.dtype("float32")):
                    raise ValueError("surprise must be float32 (S,K,T')")
    invariant = {k: meta.get(k) for k in ("layers", "sigmas", "resolution", "pooling_version", "model_id", "dtype", "protocol_hash")}
    invariant["pooling_version"] = pool
    invariant["model_id"] = meta.get("model_id", meta.get("row"))
    invariant["shape"] = list(shape)
    return invariant


def check_row(features_root: str | Path, row: str, manifest_path: str | Path,
              expected_train: int = 1372, check_debug: bool = False,
              chunk_mb: int = 16, expected_debug: int = 60) -> dict:
    """Full integrity check, including exact train IDs and optional additional Debug clips."""
    safe_name(row)
    report = {"row": row, "status": "FAIL", "expected_train": expected_train,
              "checked_train": 0, "checked_debug": 0, "errors": []}
    try:
        train, debug = manifest_ids(manifest_path, expected_train)
        main = Path(features_root) / row / "main"
        if not main.is_dir():
            raise ValueError(f"missing main directory: {main}")
        actual = {p.stem for p in main.glob("*.npz")}
        known = set(train) | set(debug)
        missing, extra = set(train) - actual, actual - known
        if missing or extra:
            raise ValueError(f"missing train={len(missing)} {sorted(missing)[:5]}; unknown={len(extra)} {sorted(extra)[:5]}")
        temporary = sorted(p.name for p in main.iterdir() if p.is_file() and (p.name.endswith(".tmp") or ".npz.tmp" in p.name))
        if temporary:
            raise ValueError(f"unfinished temporary files: {temporary[:5]}")
        if check_debug and len(debug) != expected_debug:
            raise ValueError(f"manifest Debug count {len(debug)} != {expected_debug}")
        debug_paths = {}
        if check_debug:
            for cid in debug:
                choices = [p for p in (main / (cid + ".npz"), main.parent / "debug" / (cid + ".npz")) if p.is_file()]
                if len(choices) != 1:
                    raise ValueError(f"Debug {cid}: expected exactly one archive, found {len(choices)}")
                debug_paths[cid] = choices[0]
        reference = None
        for cid, path, group in ([(cid, main / (cid + ".npz"), "train") for cid in train] +
                                 [(cid, path, "debug") for cid, path in debug_paths.items()]):
            try:
                signature = check_clip(path, row, chunk_mb)
                if reference is None:
                    reference = signature
                elif signature != reference:
                    raise ValueError("row metadata/shape/protocol_hash inconsistent")
                report["checked_" + group] += 1
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, TypeError) as exc:
                report["errors"].append(f"{cid}: {exc}")
                if len(report["errors"]) >= 20:
                    break
        report["signature"] = reference
        report["present_debug"] = len(actual & set(debug))
        report["status"] = "PASS" if not report["errors"] else "FAIL"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["errors"].append(str(exc))
    return report
