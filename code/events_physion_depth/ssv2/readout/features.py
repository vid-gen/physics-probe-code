"""Read one layer/sigma at a time; test access requires an explicit opt-in.

NPZ members are streamed, so compressed full-row arrays are never materialized.
Caches contain CPU fp16 tensors and are invalidated by source stats and protocol.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
import zipfile

import numpy as np


_SPLITS = {"train", "dev", "test"}
_CACHE_VERSION = 1


class _SourcesChanged(RuntimeError):
    """A load did not observe a stable source-file snapshot."""


def _finite(array):
    flat = array.reshape(-1)
    return all(np.isfinite(flat[start:start + 1_000_000]).all()
               for start in range(0, flat.size, 1_000_000))


def _cached_array(path, signature, output_shape):
    """Keep rejected cache tensors out of the caller's allocation lifetime."""
    import torch
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        tensor = payload["features"]
        if payload["signature"] == signature and isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float16 and tuple(tensor.shape) == output_shape:
            array = tensor.numpy()
            if _finite(array):
                return array
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile, pickle.UnpicklingError):
        pass
    return None


def _validate_records(records):
    result, seen = [], set()
    for source in records:
        row = dict(source)
        identifier = str(row.get("id", ""))
        if not identifier or identifier in {".", ".."} or "/" in identifier or "\\" in identifier:
            raise ValueError(f"invalid video id: {identifier!r}")
        if identifier in seen:
            raise ValueError(f"duplicate video id: {identifier}")
        seen.add(identifier)
        if row.get("set") not in _SPLITS:
            raise ValueError(f"invalid split for {identifier}: {row.get('set')!r}")
        if row.get("y") not in (0, 1, "0", "1"):
            raise ValueError(f"invalid binary y for {identifier}: {row.get('y')!r}")
        row["id"], row["y"] = identifier, int(row["y"])
        result.append(row)
    return result


def read_splits(path) -> list[dict]:
    """Read a CSV, preserving row order and rejecting invalid IDs/splits/labels."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"id", "set", "y"}.issubset(reader.fieldnames or []):
            raise ValueError("splits CSV requires id, set, and y columns")
        return _validate_records(reader)


def _header(handle):
    version = np.lib.format.read_magic(handle)
    shape, fortran, dtype = np.lib.format._read_array_header(handle, version)
    return tuple(shape), fortran, dtype, handle.tell()


def _metadata(archive):
    with archive.open("meta_json.npy") as handle:
        value = np.lib.format.read_array(handle, allow_pickle=False)
    if value.size != 1:
        raise ValueError("meta_json must be a scalar JSON string")
    value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    parsed = json.loads(value)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("protocol_hash"), str) or not parsed["protocol_hash"]:
        raise ValueError("meta_json requires a nonempty protocol_hash")
    return parsed


class FeatureStore:
    """Load train/dev (and explicitly authorized test) slices in split CSV order.

    ``load_log`` contains the split name for each physically opened source NPZ,
    including the initial train header probe. A cache hit opens no source NPZ.
    The mutable ``allow_test`` flag can be enabled for the final evaluation only.
    """

    def __init__(self, feature_dir, cache_dir, records, allow_test=False, use_cache=True):
        self.feature_dir = Path(feature_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.records = _validate_records(records)
        self.allow_test = bool(allow_test)
        self.use_cache = bool(use_cache) and self.cache_dir is not None
        self.load_log = []
        self._by_split = {split: [r for r in self.records if r["set"] == split] for split in _SPLITS}
        if not self._by_split["train"]:
            raise ValueError("FeatureStore requires at least one train record")
        first = self._by_split["train"][0]
        with self._open(first) as archive:
            self._metadata = _metadata(archive)
            shapes = {}
            for kind in ("global", "grid4"):
                with archive.open(f"feat_{kind}.npy") as handle:
                    shape, fortran, dtype, _ = _header(handle)
                if dtype != np.dtype(np.float16) or fortran:
                    raise ValueError(f"feat_{kind} must be C-order float16")
                shapes[kind] = shape
            shape = shapes["global"]
            if len(shape) != 4 or min(shape) < 1:
                raise ValueError(f"invalid feat_global shape: {shape}")
            if shapes["grid4"] != (*shape[:3], 16, shape[3]):
                raise ValueError(f"invalid feat_grid4 shape: {shapes['grid4']}")
            self._shape = shape

    @property
    def shape(self):
        return self._shape

    @property
    def metadata(self):
        return dict(self._metadata)

    def _open(self, record):
        if record["set"] == "test" and not self.allow_test:
            raise PermissionError("test features require allow_test=True")
        archive = zipfile.ZipFile(self.feature_dir / f"{record['id']}.npz")
        self.load_log.append(record["set"])
        return archive

    def _signature(self, records, layer, sigma, split, kind):
        sources = []
        for row in records:
            stat = (self.feature_dir / f"{row['id']}.npz").stat()
            sources.append([row["id"], stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino])
        return {"version": _CACHE_VERSION, "feature_dir": str(self.feature_dir.resolve()),
                "ids": [r["id"] for r in records], "sources": sources,
                "protocol_hash": self._metadata["protocol_hash"], "shape": list(self.shape),
                "layer": layer, "sigma": sigma, "split": split, "kind": kind}

    def load(self, layer, sigma, split, kind):
        """Return fp16 [N,T,D] global or [N,T,16,D] grid4 for one slice."""
        for attempt in range(3):
            try:
                return self._load_once(layer, sigma, split, kind)
            except _SourcesChanged:
                if attempt == 2:
                    raise

    def _load_once(self, layer, sigma, split, kind):
        if split not in _SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if split == "test" and not self.allow_test:
            raise PermissionError("test features require allow_test=True")
        if kind not in {"global", "grid4"}:
            raise ValueError(f"unknown feature kind: {kind!r}")
        if not isinstance(layer, (int, np.integer)) or not 0 <= layer < self.shape[0]:
            raise ValueError(f"layer index out of range: {layer}")
        if not isinstance(sigma, (int, np.integer)) or not 0 <= sigma < self.shape[1]:
            raise ValueError(f"sigma index out of range: {sigma}")
        layer, sigma = int(layer), int(sigma)
        records = self._by_split[split]
        tail = (self.shape[2], self.shape[3]) if kind == "global" else (self.shape[2], 16, self.shape[3])
        output_shape = (len(records), *tail)
        signature = self._signature(records, layer, sigma, split, kind)
        cache_path = None
        if self.use_cache:
            import torch
            digest = hashlib.sha256(str(self.feature_dir.resolve()).encode()).hexdigest()[:12]
            cache_path = self.cache_dir / f"{digest}_{split}_{kind}_l{layer}_s{sigma}.pt"
            if cache_path.exists():
                cached = _cached_array(cache_path, signature, output_shape)
                if cached is not None:
                    if self._signature(records, layer, sigma, split, kind) != signature:
                        raise _SourcesChanged("feature sources changed during cached slice loading; retry")
                    return cached
        output = np.empty(output_shape, dtype=np.float16)
        expected_shape = (*self.shape[:3], 16, self.shape[3]) if kind == "grid4" else self.shape
        elements = int(np.prod(tail))
        nbytes = elements * np.dtype(np.float16).itemsize
        offset = (layer * self.shape[1] + sigma) * nbytes
        for index, record in enumerate(records):
            with self._open(record) as archive:
                meta = _metadata(archive)
                if meta["protocol_hash"] != self._metadata["protocol_hash"]:
                    raise ValueError(f"protocol_hash mismatch for {record['id']}")
                with archive.open(f"feat_{kind}.npy") as handle:
                    shape, fortran, dtype, data_start = _header(handle)
                    if shape != expected_shape or dtype != np.dtype(np.float16) or fortran:
                        raise ValueError(f"invalid feat_{kind} header for {record['id']}: {shape}, {dtype}")
                    handle.seek(data_start + offset)
                    data = handle.read(nbytes)
                    if len(data) != nbytes:
                        raise ValueError(f"truncated feat_{kind} for {record['id']}")
                    view = np.frombuffer(data, dtype=np.float16).reshape(tail)
                    if not _finite(view):
                        raise ValueError(f"nonfinite feat_{kind} slice for {record['id']}")
                    output[index] = view
                    del view, data
        if self._signature(records, layer, sigma, split, kind) != signature:
            raise _SourcesChanged("feature sources changed during slice loading after bounded retries")
        if cache_path is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=self.cache_dir)
            os.close(fd)
            try:
                torch.save({"signature": signature, "features": torch.from_numpy(output)}, temporary)
                os.replace(temporary, cache_path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return output
