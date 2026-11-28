"""One-pass, source-validated IntPhys row caches and device-resident slices.

All NPZ IO happens during construction. For rows above the device budget the
complete CPU row stays in RAM, and a layer/sigma pair is copied on request.
Callers must release old slices before advancing to another pair in that mode.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import pickle
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .controls import transform_features
from .data import IndexedFeatures, ROOT, R0_POOL_VERSION, r0_pool_numpy, r0_pool_features
from .fit_memory import memory_stage

_VERSION = "intphys-full-row-fp16-r0-spatial-concat-fp64-v2"
_LEGACY_VERSION = "intphys-full-row-fp16-r0-fp64-v1"
_META_FIELDS = ("layers", "sigmas", "resolution", "pooling_version", "model_id", "dtype", "protocol_hash")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _stat(path):
    value = path.stat()
    return {"path": str(path.resolve()), "size": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def _nbytes(value):
    return value.numel() * value.element_size()


class ResidentFeatureStore:
    """FeatureStore-compatible complete row, loaded with bounded IO workers.

    ``extra_clip_ids`` preloads available Debug clips without putting them in
    the training axes. ``surprise`` keeps the old NumPy return type. Unknown
    clips are rejected rather than introducing file IO into training loops.
    """
    def __init__(self, directory, clip_ids, cache_directory=None, deadline_monotonic=None,
                 *, device="cuda", workers=4, gpu_budget_bytes=40_000_000_000,
                 extra_clip_ids=(), memory_budget_bytes=190_000_000_000):
        started = time.monotonic()
        self.directory = Path(directory)
        self.deadline_monotonic = deadline_monotonic
        self.device = torch.device(device)
        self.clip_ids = tuple(map(str, clip_ids))
        extra = tuple(map(str, extra_clip_ids))
        self.all_clip_ids = self.clip_ids + tuple(clip for clip in extra if clip not in self.clip_ids)
        if not self.clip_ids or len(set(self.all_clip_ids)) != len(self.all_clip_ids):
            raise ValueError("resident store needs nonempty unique clip IDs")
        if not 1 <= workers <= 4:
            raise ValueError("resident NPZ loading supports 1–4 workers")
        self.workers = int(workers)
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.memory_budget_bytes = int(memory_budget_bytes)
        if min(self.gpu_budget_bytes, self.memory_budget_bytes) < 1:
            raise ValueError("resident memory budgets must be positive")
        self.cache_directory = (Path(cache_directory) if cache_directory else
                                ROOT / "diffusion_encoder/results/intphys_v3/_feature_cache" / self.directory.parent.name)
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_directory / "cache_main_v2.pt"
        self.r0_cache_path = self.cache_directory / "cache_r0_v2.pt"
        self.legacy_cache_path = self.directory.parent / "cache_main.pt"
        self._lookup = {clip: i for i, clip in enumerate(self.all_clip_ids)}
        self._source_stats = [_stat(self.directory / f"{clip}.npz") for clip in self.all_clip_ids]
        self._identity = {"version": _VERSION, "directory": str(self.directory.resolve()),
                          "clip_ids": list(self.all_clip_ids), "training_clip_ids": list(self.clip_ids),
                          "source_stats": self._source_stats}
        self.cache_hit = False
        self.raw_cache_hit = self.r0_cache_hit = False
        payload = self._load_cache()
        if payload is None:
            payload = self._build_cache()
            self._atomic_save(payload)
        self._check_deadline()
        if [_stat(self.directory / f"{clip}.npz") for clip in self.all_clip_ids] != self._source_stats:
            raise ValueError("feature sources changed during resident initialization; reopen store")
        self.meta = payload["meta"]
        self.clip_meta = payload["clip_meta"]
        self.shape_global = tuple(payload["features"]["global"].shape[1:])
        self.shape_grid = tuple(payload["features"]["grid4"].shape[1:])
        self.layers, self.sigmas = list(self.meta["layers"]), list(self.meta["sigmas"])
        self.dimension = self.shape_global[-1]
        self.source_sha256 = tuple(payload["source_sha256"])
        self.source_digest = payload["source_digest"]
        self._cpu = payload["features"]
        self._surprise = payload["surprise"]
        self._r0_pools = payload["r0_means"]
        self.raw_bytes = sum(_nbytes(value) for value in self._cpu.values())
        self.r0_bytes = sum(_nbytes(value) for value in self._r0_pools.values())
        self.r0_pair_bytes = max(_nbytes(value[:, 0, 0]) for value in self._r0_pools.values())
        self.residency = "full" if self.raw_bytes + self.r0_pair_bytes <= self.gpu_budget_bytes else "layer_sigma"
        self._resident = ({pool: value.to(self.device) for pool, value in self._cpu.items()}
                          if self.residency == "full" else None)
        self._active_key = self._active = None
        self._cache_key = self._cache = None
        self.timings = {"initialization_seconds": time.monotonic() - started,
                        "cache_hit": self.cache_hit, "raw_cache_hit": self.raw_cache_hit,
                        "r0_cache_hit": self.r0_cache_hit, "workers": self.workers,
                        "raw_bytes": self.raw_bytes, "r0_bytes": self.r0_bytes,
                        "r0_pair_bytes": self.r0_pair_bytes, "residency": self.residency}
        memory_stage("resident", self.device, raw_bytes=self.raw_bytes, r0_bytes=self.r0_bytes,
                     residency=self.residency)

    def release_device_for_r0(self):
        """Release the previous sliced pair, unused by the CPU R0 interface.

        Complete-resident rows retain their original neural batching policy;
        adaptive fit budgeting already accounts for their live raw tensors.
        """
        if self.device.type != "cuda" or self.residency != "layer_sigma":
            return
        self._cache = self._cache_key = None
        self._active = self._active_key = None
        torch.cuda.empty_cache()
        memory_stage("resident_released_for_R0", self.device, raw_bytes=self.raw_bytes)

    def _check_deadline(self):
        if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
            raise TimeoutError("readout budget exhausted while loading resident row")

    def _load_cache(self):
        legacy = not self.cache_path.exists() and self.legacy_cache_path.exists()
        path = self.legacy_cache_path if legacy else self.cache_path
        if not path.exists():
            return None
        self._check_deadline()
        if path.stat().st_size > self.memory_budget_bytes:
            raise MemoryError("complete row cache exceeds CPU memory budget")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
            identity = dict(self._identity, version=_LEGACY_VERSION) if legacy else self._identity
            if payload["identity"] != identity or payload["identity_digest"] != _digest(identity):
                return None
            hashes = payload["source_sha256"]
            if len(hashes) != len(self.all_clip_ids) or any(len(d) != 64 or any(c not in "0123456789abcdef" for c in d) for d in hashes):
                return None
            if payload["source_digest"] != _digest(list(zip(self.all_clip_ids, hashes))):
                return None
            if payload["metadata_digest"] != _digest(payload["clip_meta"]) or len(payload["clip_meta"]) != len(self.all_clip_ids):
                return None
            if payload["meta"] != payload["clip_meta"][0]:
                return None
            self._validate_axes(payload["features"]["global"].shape[1:],
                                payload["features"]["grid4"].shape[1:], payload["meta"])
            for meta in payload["clip_meta"]:
                self._validate_meta(meta, payload["meta"])
            for pool, value in payload["features"].items():
                if pool not in {"global", "grid4"} or value.dtype != torch.float16 or len(value) != len(self.all_clip_ids):
                    return None
                mean = payload["r0_means"][pool]
                expected = (*value.shape[:3], 1, value.shape[-1] * (16 if pool == "grid4" and not legacy else 1))
                if tuple(mean.shape) != expected or mean.dtype != torch.float64:
                    return None
            surprise = payload["surprise"]
            if surprise is not None and (surprise.dtype != torch.float32 or surprise.ndim != 4 or len(surprise) != len(self.all_clip_ids)):
                return None
            del mean
        except (KeyError, ValueError, TypeError, RuntimeError, EOFError, OSError, pickle.UnpicklingError):
            return None
        self.raw_cache_hit = True
        if legacy:
            del payload["r0_means"]
            payload["identity"], payload["identity_digest"] = self._identity, _digest(self._identity)
            payload["r0_means"] = self._legacy_r0_means(payload)
        else:
            self.r0_cache_hit = True
        self.cache_hit = self.raw_cache_hit and self.r0_cache_hit
        return payload

    def _legacy_r0_means(self, payload):
        """Upgrade only means; raw v1 tensors are never copied or written."""
        features = payload["features"]
        shapes = {pool: (*value.shape[:3], 1, value.shape[-1] * (16 if pool == "grid4" else 1))
                  for pool, value in features.items()}
        means_bytes = sum(int(np.prod(shape)) * 8 for shape in shapes.values())
        raw_bytes = sum(_nbytes(value) for value in features.values())
        temporary_bytes = max(int(np.prod(shape[1:])) * 8 for shape in shapes.values())
        surprise_bytes = 0 if payload["surprise"] is None else _nbytes(payload["surprise"])
        if raw_bytes + means_bytes + temporary_bytes + surprise_bytes > self.memory_budget_bytes:
            raise MemoryError("v2 resident raw plus R0 means exceeds CPU memory budget")
        identity = {"version": R0_POOL_VERSION, "row_identity": self._identity,
                    "source_digest": payload["source_digest"], "shapes": shapes}
        if self.r0_cache_path.exists():
            cached = torch.load(self.r0_cache_path, map_location="cpu", weights_only=True, mmap=False)
            means = cached.get("r0_means", {})
            if cached.get("identity") == identity and set(means) == set(shapes) and all(
                    tuple(means[pool].shape) == shapes[pool] and means[pool].dtype == torch.float64
                    for pool in shapes):
                self.r0_cache_hit = True
                return means
            del cached, means
        means = {pool: torch.empty(shape, dtype=torch.float64) for pool, shape in shapes.items()}
        for index in range(len(self.all_clip_ids)):
            self._check_deadline()
            for pool, value in features.items():
                means[pool][index, :, :, 0].numpy()[...] = r0_pool_numpy(value[index].numpy(), 2)
        self._save_to(self.r0_cache_path, {"identity": identity, "r0_means": means})
        return means

    @staticmethod
    def _validate_axes(global_shape, grid_shape, meta):
        if len(global_shape) != 4 or len(grid_shape) != 5 or grid_shape[-2] != 16:
            raise ValueError("expected global L,S,T,D and grid4 L,S,T,16,D")
        if tuple(grid_shape[:3]) != tuple(global_shape[:3]) or grid_shape[-1] != global_shape[-1]:
            raise ValueError("global/grid4 axes disagree")
        if len(meta["layers"]) != global_shape[0] or len(meta["sigmas"]) != global_shape[1]:
            raise ValueError("metadata does not match feature axes")
        if any(int(axis) < 1 for axis in global_shape):
            raise ValueError("feature axes cannot be empty")

    @staticmethod
    def _validate_meta(meta, expected):
        for field in _META_FIELDS:
            if meta.get(field) != expected.get(field):
                raise ValueError(f"inconsistent row metadata: {field}")

    def _read_clip(self, index):
        self._check_deadline()
        path = self.directory / f"{self.all_clip_ids[index]}.npz"
        current_stat = _stat(path)
        if current_stat != self._source_stats[index]:
            raise ValueError(f"feature source changed before loading: {path}; expected={self._source_stats[index]}, current={current_stat}")
        encoded = path.read_bytes()
        digest = hashlib.sha256(encoded).hexdigest()
        with np.load(io.BytesIO(encoded), allow_pickle=False) as archive:
            raw = archive["meta_json"].item()
            meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            global_value, grid_value = archive["feat_global"], archive["feat_grid4"]
            surprise = archive["surprise"] if "surprise" in archive else None
        self._validate_axes(global_value.shape, grid_value.shape, meta)
        for value in (global_value, grid_value):
            if value.dtype != np.float16 or not np.isfinite(value).all():
                raise ValueError(f"invalid fp16 resident feature: {path}")
        if surprise is not None:
            if surprise.ndim != 3 or not np.isfinite(surprise).all():
                raise ValueError(f"invalid surprise: {path}")
            surprise = surprise.astype(np.float32)
        if _stat(path) != self._source_stats[index]:
            raise ValueError(f"feature source changed during loading: {path}")
        return global_value, grid_value, surprise, meta, digest

    def _build_cache(self):
        first = self._read_clip(0)
        expected_meta = first[3]
        shapes = {"global": first[0].shape, "grid4": first[1].shape}
        count = len(self.all_clip_ids)
        raw_per_clip = sum(int(np.prod(shape)) * 2 for shape in shapes.values())
        means_per_clip = 17 * int(np.prod((shapes["global"][0], shapes["global"][1], shapes["global"][-1]))) * 8
        surprise_per_clip = first[2].nbytes if first[2] is not None else 0
        estimate = count * (raw_per_clip + means_per_clip + surprise_per_clip) + self.workers * (raw_per_clip * 3 + means_per_clip)
        if estimate > self.memory_budget_bytes:
            raise MemoryError(f"resident row needs approximately {estimate} CPU bytes, budget={self.memory_budget_bytes}")
        features = {pool: torch.empty((count, *shape), dtype=torch.float16) for pool, shape in shapes.items()}
        means = {pool: torch.empty((count, *shape[:2], 1, shape[-1] * (16 if pool == "grid4" else 1)), dtype=torch.float64)
                 for pool, shape in shapes.items()}
        surprise = None if first[2] is None else torch.empty((count, *first[2].shape), dtype=torch.float32)
        clip_meta, hashes = [None] * count, [None] * count

        def assign(index, decoded):
            global_value, grid_value, surprise_value, meta, digest = decoded
            self._validate_meta(meta, expected_meta)
            for pool, value in (("global", global_value), ("grid4", grid_value)):
                if value.shape != shapes[pool]:
                    raise ValueError(f"inconsistent resident feature shape: {self.all_clip_ids[index]}")
                features[pool][index].numpy()[...] = value
                means[pool][index, :, :, 0].numpy()[...] = r0_pool_numpy(value, 2)
            if (surprise_value is None) != (surprise is None):
                raise ValueError("surprise present only for some clips")
            if surprise is not None:
                if tuple(surprise_value.shape) != tuple(surprise.shape[1:]):
                    raise ValueError("inconsistent surprise axes")
                surprise[index].numpy()[...] = surprise_value
            clip_meta[index], hashes[index] = meta, digest

        assign(0, first)
        del first
        def load(index):
            assign(index, self._read_clip(index))

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="intphys-npz") as executor:
            for _ in executor.map(load, range(1, count)):
                self._check_deadline()
        if [_stat(self.directory / f"{clip}.npz") for clip in self.all_clip_ids] != self._source_stats:
            raise ValueError("feature sources changed before publishing resident cache")
        return {"identity": self._identity, "identity_digest": _digest(self._identity),
                "meta": clip_meta[0], "clip_meta": clip_meta, "metadata_digest": _digest(clip_meta),
                "source_sha256": hashes, "source_digest": _digest(list(zip(self.all_clip_ids, hashes))),
                "features": features, "r0_means": means, "surprise": surprise}

    def _atomic_save(self, payload):
        self._save_to(self.cache_path, payload)

    def _save_to(self, path, payload):
        self._check_deadline()
        fd, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".pt.tmp", dir=self.cache_directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _indices(self, clip_ids):
        ids = tuple(map(str, clip_ids))
        try:
            return ids, [self._lookup[clip] for clip in ids]
        except KeyError as error:
            raise KeyError(f"clip {error.args[0]} was not preloaded; include it in extra_clip_ids") from error

    def _pair(self, layer, sigma):
        layer, sigma = int(layer), int(sigma)
        if not 0 <= layer < len(self.layers) or not 0 <= sigma < len(self.sigmas):
            raise IndexError("layer/sigma outside resident row")
        if self._resident is not None:
            return {pool: value[:, layer, sigma] for pool, value in self._resident.items()}
        key = (layer, sigma)
        if key != self._active_key:
            self._cache = self._cache_key = None
            self._active = self._active_key = None
            values = {pool: value[:, layer, sigma] for pool, value in self._cpu.items()}
            if sum(_nbytes(value) for value in values.values()) + self.r0_pair_bytes > self.gpu_budget_bytes:
                raise MemoryError("one layer/sigma pair exceeds the resident GPU budget")
            self._active = {pool: value.to(self.device) for pool, value in values.items()}
            self._active_key = key
        return self._active

    def load_slice(self, clip_ids, layer, sigma, pool="global", control="main", seed=0):
        ids, indices = self._indices(clip_ids)
        key = (ids, int(layer), int(sigma), pool, control, int(seed))
        if key == self._cache_key:
            return self._cache
        self._cache = self._cache_key = None
        view = IndexedFeatures(self._pair(layer, sigma)[pool], indices)
        if control in {"main", "C1", "C9", "LOCO"} or control.startswith("H3_sigma_"):
            result = view
        else:
            result = transform_features(view[:], control, seed, ids)
        self._cache_key, self._cache = key, result
        return result

    def load_r0_slice(self, clip_ids, layer, sigma, pool="global", control="main", seed=0):
        if control not in {"main", "C1", "C9", "LOCO"} and not control.startswith("H3_sigma_"):
            return r0_pool_features(self.load_slice(clip_ids, layer, sigma, pool, control, seed)[:])
        _, indices = self._indices(clip_ids)
        value = self._r0_pools[pool][:, int(layer), int(sigma)]
        return IndexedFeatures(value, indices)

    def surprise(self, clip_ids):
        _, indices = self._indices(clip_ids)
        return None if self._surprise is None else self._surprise[indices].numpy()
