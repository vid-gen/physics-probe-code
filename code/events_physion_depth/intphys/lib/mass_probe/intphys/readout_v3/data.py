"""Read-only manifest interfaces and CPU feature slices for nested IntPhys probes."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mass_probe.intphys.data import ROOT, MANIFEST_PATH, SPLITS_PATH, FRAMES_DIR

R0_POOL_VERSION = "temporal-mean-spatial-concat-fp64-v2"


def r0_pool_numpy(value, temporal_axis):
    """Mean only time, then flatten spatial cells in their fixed grid order."""
    result = value.mean(axis=temporal_axis, dtype=np.float64)
    return result.reshape(*value.shape[:temporal_axis], -1)


def r0_pool_features(value):
    """Convert raw N,T[,16],D slices to the R0 N,1,[16*]D interface."""
    import torch
    if isinstance(value, torch.Tensor):
        dimension = int(np.prod(value.shape[2:]))
        result = torch.empty((len(value), 1, dimension), dtype=torch.float64, device=value.device)
        for start in range(0, len(value), 64):
            chunk = value[start:start + 64]
            result[start:start + len(chunk), 0] = chunk.mean(dim=1, dtype=torch.float64).reshape(len(chunk), -1)
        return result
    return r0_pool_numpy(value, 1).reshape(len(value), 1, -1)


class IndexedFeatures:
    """A row view that materializes only trainer-requested chunks, not whole folds."""
    def __init__(self, source, indices):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.shape = (len(self.indices), *source.shape[1:])
        self.dtype = source.dtype
        self.ndim = len(self.shape)
        self.device = getattr(source, "device", None)

    def __getitem__(self, item):
        import torch
        if isinstance(self.source, torch.Tensor):
            row_item = item[0] if isinstance(item, tuple) else item
            if isinstance(row_item, torch.Tensor):
                row_item = row_item.detach().cpu().numpy()
            rows = torch.as_tensor(self.indices[row_item], device=self.source.device, dtype=torch.long)
            if isinstance(item, tuple):
                return self.source[(rows, *item[1:])]
            return self.source[rows]
        if isinstance(item, tuple):
            return self.source[(self.indices[item[0]], *item[1:])]
        return self.source[self.indices[item]]

    def __len__(self):
        return self.shape[0]


def load_protocol(manifest_path=MANIFEST_PATH, splits_path=SPLITS_PATH,
                  ready_path=None, require_ready=True):
    """Load the frozen interface without rewriting its groups or folds."""
    manifest_path, splits_path = Path(manifest_path), Path(splits_path)
    ready_path = Path(ready_path or manifest_path.parent / "INTERFACE_READY")
    digest = hashlib.md5(manifest_path.read_bytes()).hexdigest()
    if require_ready:
        ready = ready_path.read_text().split()
        if not ready or ready[0] != digest:
            raise ValueError("INTERFACE_READY does not match manifest MD5")
    frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    required = {"clip_id", "dataset", "subset", "law", "label", "quad_id", "group_key"}
    if not required.issubset(frame):
        raise ValueError(f"manifest missing {sorted(required - set(frame))}")
    frame["label"] = frame.label.astype(int)
    if "in_train" not in frame:
        if require_ready:
            raise ValueError("frozen manifest requires explicit in_train")
        frame["in_train"] = frame.subset.str.casefold() != "debug"
    else:
        flags = frame.in_train.astype(str).str.casefold()
        if not flags.isin(["true", "false", "1", "0"]).all():
            raise ValueError("in_train must be a boolean")
        frame["in_train"] = flags.isin(["true", "1"])
    if (frame.in_train & (frame.subset.str.casefold() == "debug")).any():
        raise ValueError("Debug cannot have in_train=true")
    if not frame.clip_id.is_unique or not set(frame.label).issubset({0, 1}):
        raise ValueError("clip IDs must be unique and labels must be 0/1")
    if "difficulty" not in frame:
        frame["difficulty"] = "Unknown"
    frame["difficulty"] = frame.difficulty.replace("", "Unknown")
    for _, quad in frame.groupby("quad_id", sort=False):
        if len(quad) != 4 or sorted(quad.label) != [0, 0, 1, 1]:
            raise ValueError(f"quad {quad.quad_id.iloc[0]} is not 2 possible + 2 impossible")
        if quad.group_key.nunique() != 1 or quad.dataset.nunique() != 1:
            raise ValueError("quadruplet crosses groups or datasets")
    splits = json.loads(splits_path.read_text())
    fingerprint = {
        "manifest_md5": digest,
        "splits_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
        "manifest_path": str(manifest_path), "splits_path": str(splits_path),
    }
    return frame.reset_index(drop=True), splits, fingerprint


class FeatureStore:
    """Load only a requested layer/sigma/pool into CPU memory.

    NPZ compression requires decoding one clip's member at a time. No full row
    or unused layer is transferred to the GPU. The single-slice cache is bounded.
    """
    def __init__(self, directory, clip_ids, cache_directory=None, deadline_monotonic=None):
        self.directory = Path(directory)
        self.deadline_monotonic = deadline_monotonic
        self.cache_directory = Path(cache_directory) if cache_directory else None
        if self.cache_directory:
            self.cache_directory.mkdir(parents=True, exist_ok=True)
        self.clip_ids = tuple(map(str, clip_ids))
        if not self.clip_ids:
            raise ValueError("empty feature store")
        with np.load(self.directory / f"{self.clip_ids[0]}.npz", allow_pickle=False) as archive:
            raw = archive["meta_json"].item()
            self.meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            self.shape_global = archive["feat_global"].shape
            self.shape_grid = archive["feat_grid4"].shape
        if len(self.shape_global) != 4 or len(self.shape_grid) != 5 or self.shape_grid[-2] != 16:
            raise ValueError("expected global L,S,T,D and grid4 L,S,T,16,D")
        if self.shape_grid[:3] != self.shape_global[:3] or self.shape_grid[-1] != self.shape_global[-1]:
            raise ValueError("global/grid4 axes disagree")
        self.layers = list(self.meta["layers"])
        self.sigmas = list(self.meta["sigmas"])
        if len(self.layers) != self.shape_global[0] or len(self.sigmas) != self.shape_global[1]:
            raise ValueError("metadata does not match feature axes")
        self.dimension = self.shape_global[-1]
        self._cache_key = self._cache = None
        self._lookup = {clip: i for i, clip in enumerate(self.clip_ids)}
        source_stats = [(clip, (self.directory / f"{clip}.npz").stat().st_size,
                         (self.directory / f"{clip}.npz").stat().st_mtime_ns) for clip in self.clip_ids]
        self._slice_signature = hashlib.sha256(json.dumps(
            {"sources": source_stats, "directory": str(self.directory.resolve()), "meta": self.meta},
            sort_keys=True).encode()).hexdigest()[:20]
        self._source_stats = source_stats
        self._r0_pools = {}

    def _member(self, clip, member):
        """Optional atomic disk cache: decode each NPZ member once, then mmap slices.

        Source SHA256 is recorded on first decode or mtime/size changes. Stable
        stat data avoids hashing the whole row again for every hyperparameter.
        """
        source = self.directory / f"{clip}.npz"
        stat = source.stat()
        fingerprint = {"path": str(source), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        expected = self.shape_global if member == "feat_global" else self.shape_grid
        cached_meta, cached_path, manifest_path = None, None, None
        if self.cache_directory:
            manifest_path = self.cache_directory / f"{clip}.json"
            cached_path = self.cache_directory / f"{clip}.{member}.npy"
            if manifest_path.exists():
                cached_meta = json.loads(manifest_path.read_text())
            if cached_meta and cached_meta.get("source_stat") != fingerprint:
                digest = hashlib.sha256()
                with source.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() == cached_meta.get("source_sha256"):
                    cached_meta["source_stat"] = fingerprint
                    temp = manifest_path.with_name(manifest_path.name + ".tmp")
                    temp.write_text(json.dumps(cached_meta))
                    os.replace(temp, manifest_path)
                else:
                    cached_meta = None
            if (cached_meta and member in cached_meta.get("members", []) and cached_path.exists()):
                meta = cached_meta["meta"]
                for field in ("layers", "sigmas", "protocol_hash"):
                    if meta.get(field) != self.meta.get(field):
                        raise ValueError(f"inconsistent metadata {field} in {clip}")
                value = np.load(cached_path, mmap_mode="r", allow_pickle=False)
                if value.shape != expected or value.dtype != np.float16:
                    raise ValueError(f"invalid disk feature cache {cached_path}")
                return value
        with np.load(source, allow_pickle=False) as archive:
            raw = archive["meta_json"].item()
            meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            for field in ("layers", "sigmas", "protocol_hash"):
                if meta.get(field) != self.meta.get(field):
                    raise ValueError(f"inconsistent metadata {field} in {clip}")
            value = archive[member]
        if value.shape != expected or value.dtype != np.float16:
            raise ValueError(f"inconsistent {member} in {clip}")
        if cached_path:
            temp = cached_path.with_name(cached_path.name + ".tmp")
            with temp.open("wb") as stream:
                np.save(stream, value, allow_pickle=False)
            os.replace(temp, cached_path)
            if cached_meta is None:
                digest = hashlib.sha256()
                with source.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                cached_meta = {"source_stat": fingerprint, "source_sha256": digest.hexdigest(),
                               "meta": meta, "members": []}
            cached_meta["members"] = sorted(set(cached_meta["members"]) | {member})
            temp = manifest_path.with_name(manifest_path.name + ".tmp")
            temp.write_text(json.dumps(cached_meta))
            os.replace(temp, manifest_path)
            del value
            return np.load(cached_path, mmap_mode="r", allow_pickle=False)
        return value

    def _slice(self, layer, sigma, pool, *, r0_mean=False):
        """Persist row slices once; subsequent folds mmap instead of copying GBs.

        R0's label-free fp64 temporal means retain all spatial cells.
        Standardization, PCA and logistic fitting remain training-fold-only.
        """
        member = {"global": "feat_global", "grid4": "feat_grid4"}[pool]
        tail = (1, self.dimension * (16 if pool == "grid4" else 1)) if r0_mean else (
            self.shape_global if pool == "global" else self.shape_grid)[2:]
        dtype = np.float64 if r0_mean else np.float16
        shape = (len(self.clip_ids), *tail)
        path = None
        if self.cache_directory:
            directory = self.cache_directory / ("slices_r0_v2" if r0_mean else "slices") / self._slice_signature
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{layer}_{sigma}_{pool}{'_r0mean' if r0_mean else ''}.npy"
            if path.exists():
                value = np.load(path, mmap_mode="r", allow_pickle=False)
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"invalid slice cache {path}")
                return value
            temporary = path.with_name(path.name + ".tmp")
            output = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=shape)
        else:
            output = np.empty(shape, dtype=dtype)
        try:
            for i, clip in enumerate(self.clip_ids):
                if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
                    raise TimeoutError("budget exhausted while caching feature slice")
                member_value = self._member(clip, member)
                value = member_value[layer, sigma]
                if not np.isfinite(value).all():
                    raise ValueError(f"nonfinite feature in {clip}")
                if r0_mean:
                    output[i, 0] = r0_pool_numpy(value, 0)
                else:
                    output[i] = value
                del member_value
            if path:
                output.flush()
                del output
                os.replace(temporary, path)
                return np.load(path, mmap_mode="r", allow_pickle=False)
            return output
        except Exception:
            del output
            if path:
                temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _write_progress(path, value):
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
        os.replace(temporary, path)

    @staticmethod
    def _flush_mean_row(value, index):
        row_bytes = int(np.prod(value.shape[1:])) * value.dtype.itemsize
        offset = value.offset % mmap.ALLOCATIONGRANULARITY + index * row_bytes
        start = offset // mmap.PAGESIZE * mmap.PAGESIZE
        end = min(len(value._mmap), offset + row_bytes)
        value._mmap.flush(start, end - start)

    def _verify_source_stat(self, index):
        clip, size, mtime_ns = self._source_stats[index]
        stat = (self.directory / f"{clip}.npz").stat()
        if (stat.st_size, stat.st_mtime_ns) != (size, mtime_ns):
            raise ValueError(f"feature source changed during R0 scan: {clip}; reopen FeatureStore")

    def _r0_pool_means(self, pool):
        """One sequential pass per pool computes all layer/sigma means.

        A store fixes its source-stat snapshot at construction. Reopening it
        after any source revision selects a different cache namespace. A scan
        additionally rejects changes during decoding and before checkpointing.
        Each flushed clip advances the atomic progress record, so interruption
        repeats at most the clip whose checkpoint has not yet been published.
        """
        if pool in self._r0_pools:
            return self._r0_pools[pool]
        member = {"global": "feat_global", "grid4": "feat_grid4"}[pool]
        member_shape = self.shape_global if pool == "global" else self.shape_grid
        dimension = self.dimension * (16 if pool == "grid4" else 1)
        shape = (len(self.clip_ids), len(self.layers), len(self.sigmas), 1, dimension)
        member_bytes = int(np.prod(member_shape)) * np.dtype(np.float16).itemsize
        temporary_bytes = len(self.layers) * len(self.sigmas) * dimension * np.dtype(np.float64).itemsize
        if member_bytes * 2 + temporary_bytes > 2_000_000_000:
            raise ValueError("one clip exceeds the R0 scan's 2GB working-memory limit")
        identity = {"version": R0_POOL_VERSION,
                    "source_stat_signature": self._slice_signature, "pool": pool,
                    "shape": list(shape), "dtype": "float64"}
        path = pending = progress_path = None
        completed = 0
        if self.cache_directory:
            directory = self.cache_directory / "r0_means_v2" / self._slice_signature
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{pool}.npy"
            pending = directory / f"{pool}.pending.npy"
            progress_path = directory / f"{pool}.progress.json"
            progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
            if progress is not None:
                if progress.get("identity") != identity:
                    raise ValueError(f"R0 mean cache identity mismatch: {progress_path}")
                completed = progress.get("completed_clips", -1)
                if not isinstance(completed, int) or not 0 <= completed <= len(self.clip_ids):
                    raise ValueError(f"invalid R0 scan progress: {progress_path}")
            if path.exists():
                if progress is None or completed != len(self.clip_ids):
                    raise ValueError(f"R0 mean file lacks a complete clip checkpoint: {path}")
                value = np.load(path, mmap_mode="r", allow_pickle=False)
                if value.shape != shape or value.dtype != np.float64:
                    raise ValueError(f"invalid R0 mean cache {path}")
                if not progress.get("complete"):
                    self._write_progress(progress_path, {"identity": identity,
                        "completed_clips": completed, "complete": True})
                self._r0_pools[pool] = value
                return value
            if pending.exists() and progress is not None:
                output = np.load(pending, mmap_mode="r+", allow_pickle=False)
                if output.shape != shape or output.dtype != np.float64:
                    raise ValueError(f"invalid pending R0 mean cache {pending}")
            else:
                completed = 0
                output = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float64, shape=shape)
                self._write_progress(progress_path, {"identity": identity,
                    "completed_clips": 0, "complete": False})
        else:
            output_bytes = int(np.prod(shape)) * np.dtype(np.float64).itemsize
            if output_bytes + member_bytes * 2 + temporary_bytes > 2_000_000_000:
                raise ValueError("R0 means need a disk cache to stay within the 2GB working-memory limit")
            output = np.empty(shape, dtype=np.float64)
        try:
            for index in range(completed, len(self.clip_ids)):
                if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
                    raise TimeoutError(f"budget exhausted during R0 {pool} scan after {index} clips")
                self._verify_source_stat(index)
                value = self._member(self.clip_ids[index], member)
                if not np.isfinite(value).all():
                    raise ValueError(f"nonfinite feature in {self.clip_ids[index]}")
                output[index, :, :, 0] = r0_pool_numpy(value, 2)
                del value
                self._verify_source_stat(index)
                if path:
                    self._flush_mean_row(output, index)
                    self._write_progress(progress_path, {"identity": identity,
                        "completed_clips": index + 1, "complete": False})
            if path:
                del output
                output = None
                os.replace(pending, path)
                self._write_progress(progress_path, {"identity": identity,
                    "completed_clips": len(self.clip_ids), "complete": True})
                output = np.load(path, mmap_mode="r", allow_pickle=False)
            self._r0_pools[pool] = output
            return output
        except Exception:
            if output is not None:
                del output
            raise

    def load_r0_slice(self, clip_ids, layer, sigma, pool="global", control="main", seed=0):
        clip_ids = tuple(map(str, clip_ids))
        if (control not in {"main", "C1", "C9", "LOCO"} and not control.startswith("H3_sigma_")) or any(
                clip not in self._lookup for clip in clip_ids):
            return r0_pool_features(self.load_slice(clip_ids, layer, sigma, pool, control, seed)[:])
        value = self._r0_pool_means(pool)[:, int(layer), int(sigma)]
        return IndexedFeatures(value, [self._lookup[str(clip)] for clip in clip_ids])

    def load_slice(self, clip_ids, layer, sigma, pool="global", control="main", seed=0):
        from .controls import transform_features
        ids = tuple(map(str, clip_ids))
        key = (ids, int(layer), int(sigma), pool, control, int(seed))
        if key == self._cache_key:
            return self._cache
        self._cache = self._cache_key = None
        if self.cache_directory and all(clip in self._lookup for clip in ids):
            value = self._slice(layer, sigma, pool)
            result = IndexedFeatures(value, [self._lookup[clip] for clip in ids])
            if control in {"main", "C1", "C9", "LOCO"} or control.startswith("H3_sigma_"):
                self._cache_key, self._cache = key, result
                return result
            result = result[:]
        else:
            member = {"global": "feat_global", "grid4": "feat_grid4"}[pool]
            shape = (self.shape_global if pool == "global" else self.shape_grid)[2:]
            result = np.empty((len(ids), *shape), dtype=np.float16)
            for i, clip in enumerate(ids):
                if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
                    raise TimeoutError("budget exhausted while loading feature slice")
                features = self._member(clip, member)
                result[i] = features[layer, sigma]
                del features
                if not np.isfinite(result[i]).all():
                    raise ValueError(f"nonfinite feature in {clip}")
        result = transform_features(result, control, seed, ids)
        self._cache_key, self._cache = key, result
        return result

    def surprise(self, clip_ids):
        values = []
        missing = False
        for clip in clip_ids:
            with np.load(self.directory / f"{clip}.npz", allow_pickle=False) as archive:
                if "surprise" not in archive:
                    missing = True
                    continue
                value = archive["surprise"]
                if value.ndim != 3 or not np.isfinite(value).all():
                    raise ValueError(f"invalid surprise for {clip}")
                values.append(value.astype(np.float32))
        if missing and values:
            raise ValueError("surprise present only for some clips")
        return np.stack(values) if values else None


class PixelFeatureStore:
    """C5 CPU frame baselines, derived once from canonical cached RGB frames."""
    def __init__(self, frames_directory=FRAMES_DIR, mode="gray32", cache_directory=None, deadline_monotonic=None,
                 *, clip_ids=None, device=None):
        if mode not in {"gray32", "frame_difference"}:
            raise ValueError(mode)
        self.directory, self.mode = Path(frames_directory), mode
        self.deadline_monotonic = deadline_monotonic
        self.cache_directory = Path(cache_directory) if cache_directory else None
        if self.cache_directory:
            self.cache_directory.mkdir(parents=True, exist_ok=True)
        self.layers, self.sigmas = [mode], ["t0"]
        self.dimension = 1024 if mode == "gray32" else 1
        self.meta = {"layers": self.layers, "sigmas": self.sigmas,
                     "protocol_hash": "C5-gray32-v1", "source": "canonical_65_RGB_frames"}
        self._cache_key = self._cache = None
        self._resident_values = None
        if clip_ids is not None:
            import torch
            ids = tuple(map(str, clip_ids))
            if not ids or len(ids) != len(set(ids)):
                raise ValueError("C5 preload needs nonempty unique clip IDs")
            value = self.load_slice(ids)
            self._resident_values = (torch.from_numpy(value).to(device) if device is not None else value)
            self._lookup = {clip: i for i, clip in enumerate(ids)}
            self.clip_ids = ids
            self.device = getattr(self._resident_values, "device", None)
            self._cache_key = self._cache = None

    def load_slice(self, clip_ids, layer=0, sigma=0, pool="global", control="main", seed=0):
        from PIL import Image
        from .controls import transform_features
        if layer != 0 or sigma != 0 or pool != "global":
            raise ValueError("C5 has one layer/sigma and global pool")
        ids = tuple(map(str, clip_ids))
        key = (ids, control, seed)
        if key == self._cache_key:
            return self._cache
        self._cache = self._cache_key = None
        if self._resident_values is not None:
            try:
                result = IndexedFeatures(self._resident_values, [self._lookup[clip] for clip in ids])
            except KeyError as error:
                raise KeyError(f"C5 clip {error.args[0]} was not preloaded") from error
            if control not in {"main", "C1", "C9", "LOCO", "C5_gray32", "C5_frame_difference"} and not control.startswith("H3_sigma_"):
                result = transform_features(result[:], control, seed, ids)
            self._cache_key, self._cache = key, result
            return result
        length = 65 if self.mode == "gray32" else 64
        output = np.empty((len(ids), length, self.dimension), dtype=np.float32)
        for i, clip in enumerate(ids):
            if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
                raise TimeoutError("budget exhausted while loading C5 frames")
            source = self.directory / f"{clip}.npy"
            stat = source.stat()
            source_signature = f"{source}:{stat.st_size}:{stat.st_mtime_ns}"
            cache = self.cache_directory / f"{clip}.npz" if self.cache_directory else None
            if cache and cache.exists():
                with np.load(cache, allow_pickle=False) as archive:
                    if archive["source_signature"].item() == source_signature:
                        cached = archive["feat_global"]
                        if cached.shape != (1, 1, length, self.dimension) or not np.isfinite(cached).all():
                            raise ValueError(f"invalid C5 cache {cache}")
                        output[i] = cached[0, 0]
                        continue
            frames = np.load(source, mmap_mode="r", allow_pickle=False)
            if frames.dtype != np.uint8 or frames.shape[0] != 65 or frames.shape[-1] != 3:
                raise ValueError(f"C5 needs canonical 65-frame RGB uint8 cache: {clip}")
            if self.mode == "gray32":
                gray = np.stack([np.asarray(Image.fromarray(f).convert("L").resize((32, 32), Image.Resampling.BILINEAR),
                                            dtype=np.float32).reshape(-1) / 255. for f in frames])
                output[i] = gray
            else:
                previous = None
                energy = []
                for f in frames:
                    gray_source = np.asarray(Image.fromarray(f).convert("L"), dtype=np.float32) / 255.
                    if previous is not None:
                        energy.append(np.square(gray_source - previous).mean())
                    previous = gray_source
                output[i, :, 0] = energy
            if cache:
                temporary = cache.with_name(cache.name + ".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, feat_global=output[i][None, None],
                                        source_signature=source_signature, meta_json=json.dumps(self.meta))
                os.replace(temporary, cache)
        self._cache_key, self._cache = key, transform_features(output, control, seed, ids)
        return self._cache
