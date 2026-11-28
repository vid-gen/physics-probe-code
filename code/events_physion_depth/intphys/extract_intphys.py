#!/usr/bin/env python3
"""IntPhys feature extraction for the venc checkpoints (video-encoder IntPhys), frame-extractor-compatible npz output.

Input protocol = frame-extractor (probe_repo/scripts/intphys/frame-extractor/run_row.py + frame_io.VJEPAEncoder):
  frame cache ROOT/data/intphys_frames/<clip>.npy uint8 (65,384,384,3); the first 64 real frames are handed to
  venc Encoder.forward_layers (the adapter does its own normalisation and resize/pad, protocol §2/§4).
Pooling = frame_io.pool_time / pool_grid4 (imported, fp32, exact-area 4x4 row-major), per returned layer.
  Encoders with T'=64 tokens in time (tubelet 1, e.g. VideoPrism) are averaged over adjacent pairs -> T'=32
  (linear, so identical to pooling tubelet-2 token pairs); the pooling_version records it.
Output ROOT/features_venc/intphys/<ckpt>/main/<clip>.npz with feat_global (L,1,32,D) fp16, feat_grid4
  (L,1,32,16,D) fp16, meta_json (frame-extractor keys + protocol_hash) -- the frozen v3 ResidentFeatureStore reads it as is.
  All 1432 manifest clips (1372 in_train + 60 IntPhys2 Debug) go to the same main/ directory (v3 looks for Debug
  there; Debug never enters training).
Idempotent: a clip is skipped when its npz exists with the same protocol_hash (atomic .tmp+fsync+rename writes
  make partial files impossible); --verify-existing additionally re-reads arrays (frame-extractor check_existing).
Shards: 0-based contiguous k/n over the 1432 clips. SIGTERM finishes the current clip, then exits 75.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C

ADAPTER_VERSION = "venc-intphys-E-I-v1"


def _load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def t04():
    """Frozen frame-extractor driver helpers (read-only import): manifest check, make_protocol, atomic_save, sidecar..."""
    return _load_file_module("_ei_t04_run_row", C.T04 / "run_row.py")


def frame_io():
    had = "HF_HUB_OFFLINE" in os.environ
    sys.path.insert(0, str(C.SRC))
    import mass_probe.intphys.frame_io as fio
    if not had:
        os.environ.pop("HF_HUB_OFFLINE", None)
    return fio


def get_loader(fake):
    if fake:
        sys.path.insert(0, str(HERE / "tests"))
        from fake_encoder import load_encoder
        return load_encoder
    sys.path.insert(0, str(C.CODE))
    from venc import load_encoder
    return load_encoder


def _spec(enc):
    spec = enc.spec if isinstance(enc.spec, dict) else dict(vars(enc.spec))
    return json.loads(json.dumps(spec, default=str))


def build_metadata(ckpt, spec, layer_names, dim, native_t, token_hw, pool_version):
    res = spec.get("input_res")
    res = [int(res), int(res)] if isinstance(res, (int, float)) else [int(v) for v in (res or [384, 384])][-2:]
    return dict(model=ckpt, layers=list(layer_names), sigmas=["t0"], T_prime=32,
                source_indices=list(range(64)), source_indices_domain="65-frame cache",
                resolution=res, cache_resolution=[384, 384], pooling_version=pool_version,
                dim=int(dim), dtype="float16", adapter_version=ADAPTER_VERSION,
                frames_per_forward=64, native_T_prime=int(native_t), token_grid=[int(native_t), *map(int, token_hw)],
                time_pair_mean=(native_t == 64), venc_spec=spec,
                hook="venc Encoder.forward_layers (per-layer spatiotemporal token grid)", attention_mask=None)


class Pooler:
    """Per-layer pooling into the frame-extractor fp16 layout."""

    def __init__(self, fio, torch, device):
        self.fio, self.torch, self.device = fio, torch, device

    def pool_layer(self, z):
        torch = self.torch
        if not torch.is_tensor(z):
            z = torch.from_numpy(np.asarray(z))
        if z.ndim == 5 and z.shape[0] == 1:
            z = z[0]
        if z.ndim != 4:
            raise ValueError(f"expected (T',h,w,D) token grid, got {tuple(z.shape)}")
        z = z.to(self.device)
        g = self.fio.pool_time(z)
        c = self.fio.pool_grid4(z)
        t = g.shape[0]
        if t == 64:
            g = g.reshape(32, 2, *g.shape[1:]).mean(1)
            c = c.reshape(32, 2, *c.shape[1:]).mean(1)
        elif t != 32:
            raise ValueError(f"T'={t}; only 32 or 64 temporal tokens are supported")
        return g.cpu().numpy(), c.cpu().numpy(), t, tuple(z.shape[1:3])


def store(out, layer, g, c):
    """Same checks/casts as frame_io._store_pooled (numpy fp32 -> fp16 assignment, zero-pad narrower layers)."""
    if not np.isfinite(g).all() or not np.isfinite(c).all():
        raise ValueError(f"nonfinite pooled features at layer {layer}")
    fmax = np.finfo(np.float16).max
    if np.any(np.abs(g) > fmax) or np.any(np.abs(c) > fmax):
        raise ValueError(f"fp16 overflow at layer {layer}")
    width = g.shape[-1]
    if width > out["feat_global"].shape[-1]:
        raise ValueError(f"layer {layer} width {width} exceeds metadata dim")
    out["feat_global"][layer, 0, :, :width] = g
    out["feat_grid4"][layer, 0, :, :, :width] = c


class Extractor:
    """Wraps a venc Encoder; first encode() fixes metadata (layer count/dim/T') from the actual outputs."""

    def __init__(self, ckpt, enc, fio, torch, device):
        self.ckpt, self.enc, self.torch = ckpt, enc, torch
        self.pooler = Pooler(fio, torch, device)
        self.spec = _spec(enc)
        self.metadata = None
        import inspect
        self.streaming = "on_layer" in inspect.signature(enc.forward_layers).parameters

    def encode(self, rgb):
        frames = np.ascontiguousarray(rgb[:64])
        if self.streaming:
            got = {}
            with self.torch.inference_mode():
                rest = self.enc.forward_layers(frames, layers=None,
                                               on_layer=lambda i, z: got.__setitem__(i, self.pooler.pool_layer(z)))
            if rest:
                raise ValueError("on_layer mode returned grids")
            pooled = [got[i] for i in sorted(got)]
            if sorted(got) != list(range(len(got))):
                raise ValueError(f"non-contiguous layer callbacks {sorted(got)[:5]}")
        else:
            with self.torch.inference_mode():
                maps = list(self.enc.forward_layers(frames, layers=None))
            pooled = []
            for i in range(len(maps)):
                z = maps[i]
                maps[i] = None
                pooled.append(self.pooler.pool_layer(z))
                del z
            del maps
        if not pooled:
            raise ValueError("forward_layers returned no layers")
        native_t, hw = pooled[0][2], pooled[0][3]
        dim = max(p[0].shape[-1] for p in pooled)
        names = self.spec.get("layer_names") or [f"blocks.{i}" for i in range(len(pooled))]
        if len(names) != len(pooled):
            raise ValueError(f"spec layer_names {len(names)} != returned layers {len(pooled)}")
        pool_version = self.pooler.fio.POOL_VERSION + ("+tpair-mean-v1" if native_t == 64 else "")
        meta = build_metadata(self.ckpt, self.spec, names, dim, native_t, hw, pool_version)
        if self.metadata is None:
            self.metadata = meta
        elif meta != self.metadata:
            raise ValueError("encoder metadata changed between clips")
        out = {"feat_global": np.zeros((len(pooled), 1, 32, dim), np.float16),
               "feat_grid4": np.zeros((len(pooled), 1, 32, 16, dim), np.float16)}
        for i, (g, c, t, _) in enumerate(pooled):
            if t != native_t:
                raise ValueError("layers disagree on T'")
            store(out, i, g, c)
        return out


def light_existing(path, protocol_hash):
    """Cheap skip check: complete zip with both arrays and matching protocol_hash in meta_json."""
    if not path.exists():
        return False, "absent"
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if not {"feat_global.npy", "feat_grid4.npy", "meta_json.npy"} <= names:
                return False, "missing members"
        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(str(payload["meta_json"].item()))
        if protocol_hash is None:
            return meta.get("adapter_version") == ADAPTER_VERSION, "adapter-only check"
        return meta.get("protocol_hash") == protocol_hash, "protocol_hash"
    except Exception as error:
        return False, f"unreadable: {type(error).__name__}"


def stored_protocol_hash(directory):
    """protocol_hash of any existing clip (lets a resumed shard skip without loading the model)."""
    for p in sorted(Path(directory).glob("*.npz"))[:3]:
        try:
            with np.load(p, allow_pickle=False) as payload:
                return json.loads(str(payload["meta_json"].item())).get("protocol_hash")
        except Exception:
            continue
    return None


class Prefetch:
    """One background thread reads the next clip's 64 frames (I/O overlap; uses no extra torch threads)."""

    def __init__(self, paths):
        self.paths, self.next = list(paths), None

    def _load(self, path):
        box = {}

        def run():
            try:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if arr.shape != (65, 384, 384, 3) or arr.dtype != np.uint8:
                    raise ValueError(f"{path}: expected uint8 (65,384,384,3), got {arr.shape} {arr.dtype}")
                box["x"] = np.array(arr[:64])
            except Exception as error:
                box["e"] = error
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th, box

    def get(self, i):
        th, box, _ = self.next if self.next is not None and self.next[2] == i else (*self._load(self.paths[i]), i)
        th.join()
        self.next = (*self._load(self.paths[i + 1]), i + 1) if i + 1 < len(self.paths) else None
        if "e" in box:
            raise box["e"]
        return box["x"]


def select(clips, shard, limit=None, only=None):
    if only:
        unknown = set(only) - set(clips)
        if unknown:
            raise ValueError(f"unknown clips {sorted(unknown)[:5]}")
        clips = [c for c in clips if c in set(only)]
    k, n = shard
    part = clips[k * len(clips) // n:(k + 1) * len(clips) // n]
    return part if limit is None else part[:limit]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--clips", help="comma-separated clip ids")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root", default=str(C.FEAT_ROOT))
    ap.add_argument("--fake", action="store_true", help="tests/fake_encoder.py instead of venc (CPU unit test)")
    ap.add_argument("--fake-kw", default="{}", help="JSON kwargs for the fake encoder")
    ap.add_argument("--verify-existing", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore EXTRACT_DONE marker")
    ap.add_argument("--log", help="jsonl log path (default logs/<ckpt>/extract_<k>of<n>.jsonl)")
    ap.add_argument("--random-init", action="store_true", help="random-init control: randinit.py, out dir <ckpt>_randinit")
    a = ap.parse_args()
    out_ckpt = a.ckpt + ("_randinit" if a.random_init else "")
    k, n = map(int, a.shard.split("/"))
    if not (n >= 1 and 0 <= k < n):
        ap.error("bad --shard")
    out_root = Path(a.out_root)
    if C.done_marker(out_ckpt, out_root).exists() and not a.force and not a.clips and a.limit is None:
        print(json.dumps({"event": "skip_done_marker", "ckpt": a.ckpt}))
        return 0
    R = t04()
    rows, manifest_md5 = R.read_manifest()
    by_id = {r["clip_id"]: r for r in rows}
    clips = select(C.expected_clips(C.manifest_rows()), (k, n), a.limit,
                   a.clips.split(",") if a.clips else None)
    outdir = C.feat_dir(out_ckpt, out_root)
    outdir.mkdir(parents=True, exist_ok=True)
    logpath = Path(a.log) if a.log else C.LOGS / out_ckpt / f"extract_{k}of{n}.jsonl"
    logpath.parent.mkdir(parents=True, exist_ok=True)
    logf = logpath.open("a", buffering=1)

    def log(event, echo=True, **kw):
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, "pid": os.getpid(), **kw}
        line = json.dumps(rec, default=str)
        logf.write(line + "\n")
        if echo:
            print(line, flush=True)

    t_start = time.perf_counter()
    known_hash = stored_protocol_hash(outdir)
    if known_hash and not a.verify_existing:
        todo = [c for c in clips if not light_existing(outdir / f"{c}.npz", known_hash)[0]]
    else:
        todo = list(clips)
    log("startup", ckpt=a.ckpt, shard=[k, n], selected=len(clips), todo=len(todo), manifest_md5=manifest_md5,
        out=str(outdir), fake=a.fake, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not todo:
        log("finished", completed=0, skipped=len(clips), total_s=time.perf_counter() - t_start)
        return 0
    stopping = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__("flag", True))
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    fio = frame_io()
    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    load_encoder = get_loader(a.fake)
    rand_desc = None
    if a.random_init:
        sys.path.insert(0, str(C.EI))
        import randinit
        if a.ckpt.startswith("vjepa21_"):
            rand_desc = randinit.patch_vjepa21()
        else:
            raise SystemExit(f"no random-init recipe for {a.ckpt}")
    t0 = time.perf_counter()
    if a.fake:
        enc = load_encoder(a.ckpt, device=device, **json.loads(a.fake_kw))
    else:
        enc = load_encoder(a.ckpt, device=device, dtype=torch.bfloat16)
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.cuda.synchronize()
    ex = Extractor(a.ckpt, enc, fio, torch, device)
    if rand_desc:
        ex.spec["random_init"] = rand_desc
    log("loaded", load_s=time.perf_counter() - t0, spec=ex.spec)
    paths = [C.FRAMES / f"{c}.npy" for c in todo]
    pre = Prefetch(paths)
    done = skipped = 0
    protocol = protocol_hash = None
    sum_fwd = 0.0
    try:
        for i, clip in enumerate(todo):
            if stopping["flag"]:
                break
            path = outdir / f"{clip}.npz"
            if protocol_hash is not None:
                ok, why = (R.check_existing(path, protocol, protocol_hash) if a.verify_existing
                           else light_existing(path, protocol_hash))
                if ok:
                    skipped += 1
                    continue
            c0 = time.perf_counter()
            rgb = pre.get(i)
            sidecar, sidecar_path = R.read_sidecar(C.FRAMES / f"{clip}.npy")
            if sidecar.get("clip_id", clip) != clip:
                raise ValueError(f"{clip}: sidecar clip_id mismatch")
            if is_cuda:
                torch.cuda.reset_peak_memory_stats()
            f0 = time.perf_counter()
            feats = ex.encode(rgb)
            if is_cuda:
                torch.cuda.synchronize()
            fwd = time.perf_counter() - f0
            if protocol is None:
                protocol, protocol_hash = R.make_protocol(ex.metadata)
                log("protocol", protocol=protocol, protocol_hash=protocol_hash, metadata=ex.metadata)
                if known_hash and known_hash != protocol_hash:
                    raise RuntimeError(f"existing files have protocol_hash {known_hash} != {protocol_hash}; "
                                       "move them away before re-extracting")
                ok, _ = (R.check_existing(path, protocol, protocol_hash) if a.verify_existing
                         else light_existing(path, protocol_hash))
                if ok:
                    skipped += 1
                    continue
            R.validate_features(feats, protocol)
            original = np.asarray(sidecar["source_indices"])
            meta = {**R.json_value(ex.metadata), **protocol, "protocol_hash": protocol_hash,
                    "T'": protocol["T_prime"], "dtype": "float16", "row": a.ckpt, "group": "main",
                    "clip_id": clip, "clip": by_id[clip], "manifest_md5": manifest_md5,
                    "cache_indices": protocol["source_indices"],
                    "original_source_indices": original.tolist(),
                    "input_original_source_indices": original[np.asarray(protocol["source_indices"])].tolist(),
                    "frame_cache_sidecar": R.json_value(sidecar), "frame_cache_sidecar_path": str(sidecar_path)}
            w0 = time.perf_counter()
            R.atomic_save(path, feats, meta)
            done += 1
            sum_fwd += fwd
            peak = torch.cuda.max_memory_allocated() / 2**30 if is_cuda else 0.0
            log("clip_done", echo=(done <= 3 or done % 100 == 0), clip_id=clip, i=i, forward_s=round(fwd, 3),
                write_s=round(time.perf_counter() - w0, 3), total_s=round(time.perf_counter() - c0, 3),
                peak_alloc_gib=round(peak, 2))
            del feats, rgb
        rc = 75 if stopping["flag"] else 0
        log("finished", completed=done, skipped=skipped + (len(clips) - len(todo)), terminated=stopping["flag"],
            mean_forward_s=(sum_fwd / done if done else None), total_s=time.perf_counter() - t_start,
            protocol_hash=protocol_hash)
        return rc
    except Exception as error:
        log("failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        return 1
    finally:
        close = getattr(enc, "close", None)
        if callable(close):
            close()
        logf.close()


if __name__ == "__main__":
    raise SystemExit(main())
