"""Shim: disk-backed drop-in for the frozen IntPhys ResidentFeatureStore.

Why: the frozen stores keep the whole row in CPU RAM (v1 budget 160 GB, v3 190 GB).
ltx25_22b needs ~258 GB and minimax_h3 ~785 GB of fp16 features, above both budgets
and (for H3) above the 440 GiB cgroup of the batch job.

What is identical to the frozen store (same module, same methods inherited):
  load_slice / load_r0_slice / surprise / _indices / release_device_for_r0 (v3),
  residency policy, GPU budget check, clip order (training ids then Debug extras),
  per-clip validation (axes, fp16, finite, metadata fields), r0 means computed with the
  exact same numpy expressions on the same full-clip arrays (bitwise identical fp64),
  v1 keeps r0 means on the device, v3 keeps them on CPU.
What differs (storage only): raw fp16 features are not held in RAM; a requested
(layer, sigma) pair is read from the NPZ members (ZIP_STORED) with os.pread.
r0 means are cached as .npy (memory-mapped) under LAZY_STORE_CACHE_ROOT/<row>/.
This file never modifies frozen code; wrappers swap the class into the pipeline module.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import zipfile

import numpy as np
import torch

SHIM_VERSION = "s3b4-lazy-npz-pread-v1"
CACHE_ROOT = Path(os.environ.get("LAZY_STORE_CACHE_ROOT",
                  os.path.join(os.environ.get("OUTPUT_ROOT", "./outputs"), "lazy_store_cache")))


def _member_offset(path, name):
    """Absolute byte offset, shape and dtype of an uncompressed .npy member inside an .npz."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}:{name} is compressed; pread slicing needs ZIP_STORED")
    with open(path, "rb") as stream:
        stream.seek(info.header_offset)
        local = stream.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header {path}:{name}")
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        stream.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        offset = stream.tell()
    if fortran or dtype != np.float16:
        raise ValueError(f"{path}:{name} must be C-order float16")
    return offset, tuple(shape)


def make_lazy_store(module):
    """Return a subclass of ``module.ResidentFeatureStore`` (module = readout.resident or readout_v3.resident)."""
    Base = module.ResidentFeatureStore
    is_v3 = hasattr(Base, "release_device_for_r0")

    class LazyRowStore(Base):
        def __init__(self, directory, clip_ids, cache_directory=None, deadline_monotonic=None,
                     *, device="cuda", workers=4, gpu_budget_bytes=40_000_000_000,
                     extra_clip_ids=(), memory_budget_bytes=None):
            started = time.monotonic()
            self.directory = Path(directory)
            self.deadline_monotonic = deadline_monotonic
            self.device = torch.device(device)
            self.clip_ids = tuple(map(str, clip_ids))
            extra = tuple(map(str, extra_clip_ids))
            self.all_clip_ids = self.clip_ids + tuple(clip for clip in extra if clip not in self.clip_ids)
            if not self.clip_ids or len(set(self.all_clip_ids)) != len(self.all_clip_ids):
                raise ValueError("resident store needs nonempty unique clip IDs")
            self.workers = int(min(max(workers, 1), 4))
            self.gpu_budget_bytes = int(gpu_budget_bytes)
            self.memory_budget_bytes = None if memory_budget_bytes is None else int(memory_budget_bytes)
            self.frozen_cache_directory_argument = None if cache_directory is None else str(cache_directory)
            self._lookup = {clip: i for i, clip in enumerate(self.all_clip_ids)}
            self._source_stats = [module._stat(self.directory / f"{clip}.npz") for clip in self.all_clip_ids]
            self._identity = {"version": module._VERSION, "directory": str(self.directory.resolve()),
                              "clip_ids": list(self.all_clip_ids), "training_clip_ids": list(self.clip_ids),
                              "source_stats": self._source_stats}
            self.cache_hit = False
            if is_v3:
                self.raw_cache_hit = self.r0_cache_hit = False
            row = self.directory.resolve().parent.name
            key = module._digest({"shim": SHIM_VERSION, "directory": str(self.directory.resolve()),
                                  "clip_ids": list(self.all_clip_ids), "source_stats": self._source_stats})
            self.lazy_directory = CACHE_ROOT / row / key[:16]
            self.lazy_directory.mkdir(parents=True, exist_ok=True)
            with open(self.lazy_directory / "build.lock", "a+") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                index = self._load_index(key)
                built = index is None
                if built:
                    index = self._build(key)
            self._check_deadline()
            if [module._stat(self.directory / f"{clip}.npz") for clip in self.all_clip_ids] != self._source_stats:
                raise ValueError("feature sources changed during resident initialization; reopen store")
            self.meta = index["clip_meta"][0]
            self.clip_meta = index["clip_meta"]
            count = len(self.all_clip_ids)
            self.shape_global = tuple(index["shape_global"])
            self.shape_grid = tuple(index["shape_grid"])
            self.layers, self.sigmas = list(self.meta["layers"]), list(self.meta["sigmas"])
            self.dimension = self.shape_global[-1]
            self.source_sha256 = tuple(index["source_sha256"])
            self.source_digest = module._digest(list(zip(self.all_clip_ids, self.source_sha256)))
            self._offsets = index["offsets"]
            self._cpu = None
            surprise_path = self.lazy_directory / "surprise.npy"
            self._surprise = torch.from_numpy(np.load(surprise_path)) if surprise_path.exists() else None
            names = {"global": "r0_global.npy", "grid4": "r0v3_grid4.npy" if is_v3 else "r0v1_grid4.npy"}
            pools = {pool: torch.from_numpy(np.load(self.lazy_directory / name, mmap_mode="c"))
                     for pool, name in names.items()}
            per_clip = {"global": int(np.prod(self.shape_global)) * 2, "grid4": int(np.prod(self.shape_grid)) * 2}
            self.raw_bytes = count * sum(per_clip.values())
            if is_v3:
                self._r0_pools = pools
                self.r0_bytes = sum(module._nbytes(value) for value in self._r0_pools.values())
                self.r0_pair_bytes = max(module._nbytes(value[:, 0, 0]) for value in self._r0_pools.values())
                self.residency = "full" if self.raw_bytes + self.r0_pair_bytes <= self.gpu_budget_bytes else "layer_sigma"
            else:
                self._r0_pools = {pool: value.to(self.device) for pool, value in pools.items()}
                self.r0_bytes = sum(module._nbytes(value) for value in self._r0_pools.values())
                self.residency = "full" if self.raw_bytes + self.r0_bytes <= self.gpu_budget_bytes else "layer_sigma"
            if self.residency != "layer_sigma":
                raise RuntimeError("lazy shim only supports rows the frozen store would run as layer_sigma")
            self._resident = None
            self._active_key = self._active = None
            self._cache_key = self._cache = None
            self.timings = {"initialization_seconds": time.monotonic() - started,
                            "cache_hit": self.cache_hit, "workers": self.workers,
                            "raw_bytes": self.raw_bytes, "r0_bytes": self.r0_bytes,
                            "residency": self.residency}
            if is_v3:
                self.timings.update(raw_cache_hit=self.raw_cache_hit, r0_cache_hit=self.r0_cache_hit,
                                    r0_pair_bytes=self.r0_pair_bytes)
            self.timings["s3b4_shim"] = {"version": SHIM_VERSION, "lazy_directory": str(self.lazy_directory),
                                         "built_this_invocation": built}
            self.pair_load_seconds = 0.
            self.pair_loads = 0
            if is_v3:
                module.memory_stage("resident", self.device, raw_bytes=self.raw_bytes, r0_bytes=self.r0_bytes,
                                    residency=self.residency)

        def _load_index(self, key):
            path = self.lazy_directory / "index.json"
            if not path.exists():
                return None
            index = json.loads(path.read_text())
            if index.get("key") != key or index.get("status") != "complete":
                return None
            return index

        def _decode(self, i):
            self._check_deadline()
            clip = self.all_clip_ids[i]
            path = self.directory / f"{clip}.npz"
            if module._stat(path) != self._source_stats[i]:
                raise ValueError(f"feature source changed before loading: {path}")
            encoded = path.read_bytes()
            digest = hashlib.sha256(encoded).hexdigest()
            with np.load(io.BytesIO(encoded), allow_pickle=False) as archive:
                raw = archive["meta_json"].item()
                meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
                global_value, grid_value = archive["feat_global"], archive["feat_grid4"]
                surprise = archive["surprise"] if "surprise" in archive else None
            del encoded
            Base._validate_axes(global_value.shape, grid_value.shape, meta)
            for value in (global_value, grid_value):
                if value.dtype != np.float16 or not np.isfinite(value).all():
                    raise ValueError(f"invalid fp16 resident feature: {path}")
            if surprise is not None:
                if surprise.ndim != 3 or not np.isfinite(surprise).all():
                    raise ValueError(f"invalid surprise: {path}")
                surprise = surprise.astype(np.float32)
            if module._stat(path) != self._source_stats[i]:
                raise ValueError(f"feature source changed during loading: {path}")
            offsets = {}
            for name, value in (("feat_global", global_value), ("feat_grid4", grid_value)):
                offset, shape = _member_offset(path, name + ".npy")
                if shape != value.shape:
                    raise ValueError(f"member header shape mismatch {path}:{name}")
                offsets[name] = offset
            r0_global = global_value.mean(axis=2, dtype=np.float64)
            r0v1_grid = grid_value.mean(axis=3, dtype=np.float64).mean(axis=2, dtype=np.float64)
            r0v3_grid = grid_value.mean(axis=2, dtype=np.float64).reshape(*grid_value.shape[:2], -1)
            return dict(meta=meta, digest=digest, offsets=offsets, surprise=surprise,
                        shape_global=global_value.shape, shape_grid=grid_value.shape,
                        r0_global=r0_global, r0v1_grid=r0v1_grid, r0v3_grid=r0v3_grid)

        def _build(self, key):
            started = time.monotonic()
            count = len(self.all_clip_ids)
            first = self._decode(0)
            expected_meta = first["meta"]
            L, S, T, D = first["shape_global"]
            mm = {
                "r0_global": np.lib.format.open_memmap(self.lazy_directory / "r0_global.npy.tmp.npy", "w+", np.float64, (count, L, S, 1, D)),
                "r0v1_grid": np.lib.format.open_memmap(self.lazy_directory / "r0v1_grid4.npy.tmp.npy", "w+", np.float64, (count, L, S, 1, D)),
                "r0v3_grid": np.lib.format.open_memmap(self.lazy_directory / "r0v3_grid4.npy.tmp.npy", "w+", np.float64, (count, L, S, 1, 16 * D)),
            }
            surprise = None if first["surprise"] is None else np.empty((count, *first["surprise"].shape), np.float32)
            shape_global0, shape_grid0 = first["shape_global"], first["shape_grid"]
            clip_meta, hashes, offsets = [None] * count, [None] * count, [None] * count

            def assign(i, d):
                Base._validate_meta(d["meta"], expected_meta)
                if d["shape_global"] != shape_global0 or d["shape_grid"] != shape_grid0:
                    raise ValueError(f"inconsistent resident feature shape: {self.all_clip_ids[i]}")
                for name in mm:
                    mm[name][i, :, :, 0] = d[name]
                if (d["surprise"] is None) != (surprise is None):
                    raise ValueError("surprise present only for some clips")
                if surprise is not None:
                    if tuple(d["surprise"].shape) != tuple(surprise.shape[1:]):
                        raise ValueError("inconsistent surprise axes")
                    surprise[i] = d["surprise"]
                clip_meta[i], hashes[i], offsets[i] = d["meta"], d["digest"], d["offsets"]

            assign(0, first)
            del first

            def load(i):
                assign(i, self._decode(i))
                return i

            done = 1
            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="s3b4-npz") as executor:
                for _ in executor.map(load, range(1, count)):
                    done += 1
                    if done % 64 == 0:
                        for array in mm.values():
                            array.flush()
                    if done % 100 == 0:
                        print(f"[s3b4_lazy] built {done}/{count} clips in {time.monotonic() - started:.0f}s", flush=True)
            for name, target in (("r0_global", "r0_global.npy"), ("r0v1_grid", "r0v1_grid4.npy"), ("r0v3_grid", "r0v3_grid4.npy")):
                mm[name].flush()
                del mm[name]
                os.replace(self.lazy_directory / f"{target}.tmp.npy", self.lazy_directory / target)
            if surprise is not None:
                np.save(self.lazy_directory / "surprise.npy", surprise)
            index = {"key": key, "status": "complete", "shim": SHIM_VERSION, "row_directory": str(self.directory.resolve()),
                     "clip_ids": list(self.all_clip_ids), "clip_meta": clip_meta, "source_sha256": hashes,
                     "offsets": offsets, "shape_global": [L, S, T, D], "shape_grid": [L, S, T, 16, D],
                     "build_seconds": time.monotonic() - started}
            temporary = self.lazy_directory / "index.json.tmp"
            temporary.write_text(json.dumps(index))
            os.replace(temporary, self.lazy_directory / "index.json")
            return index

        def _read_pair(self, layer, sigma):
            count = len(self.all_clip_ids)
            L, S = self.shape_global[:2]
            specs = {"global": ("feat_global", self.shape_global), "grid4": ("feat_grid4", self.shape_grid)}
            out = {}
            for pool, (member, shape) in specs.items():
                inner = tuple(shape[2:])
                elements = int(np.prod(inner))
                out[pool] = (member, np.empty((count, *inner), dtype=np.float16), elements)

            def read(i):
                path = self.directory / f"{self.all_clip_ids[i]}.npz"
                fd = os.open(path, os.O_RDONLY)
                try:
                    st = os.fstat(fd)
                    if st.st_size != self._source_stats[i]["size"] or st.st_mtime_ns != self._source_stats[i]["mtime_ns"]:
                        raise ValueError(f"feature source changed after build: {path}")
                    for pool, (member, array, elements) in out.items():
                        start = self._offsets[i][member] + (layer * S + sigma) * elements * 2
                        nbytes = elements * 2
                        view = memoryview(array[i].reshape(-1).view(np.uint8))
                        got = 0
                        while got < nbytes:
                            n = os.preadv(fd, [view[got:]], start + got)
                            if n <= 0:
                                raise OSError(f"short read {path}")
                            got += n
                finally:
                    os.close(fd)

            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="s3b4-pair") as executor:
                list(executor.map(read, range(count)))
            return {pool: torch.from_numpy(array) for pool, (_, array, _) in out.items()}

        def _pair(self, layer, sigma):
            layer, sigma = int(layer), int(sigma)
            if not 0 <= layer < len(self.layers) or not 0 <= sigma < len(self.sigmas):
                raise IndexError("layer/sigma outside resident row")
            key = (layer, sigma)
            if key != self._active_key:
                self._cache = self._cache_key = None
                self._active = self._active_key = None
                started = time.monotonic()
                values = self._read_pair(layer, sigma)
                budget_extra = self.r0_pair_bytes if is_v3 else self.r0_bytes
                if sum(module._nbytes(value) for value in values.values()) + budget_extra > self.gpu_budget_bytes:
                    raise MemoryError("one layer/sigma pair exceeds the resident GPU budget")
                self._active = {pool: value.to(self.device) for pool, value in values.items()}
                del values
                self._active_key = key
                self.pair_loads += 1
                self.pair_load_seconds += time.monotonic() - started
            return self._active

    LazyRowStore.__name__ = LazyRowStore.__qualname__ = "LazyRowStore_" + ("v3" if is_v3 else "v1")
    return LazyRowStore
