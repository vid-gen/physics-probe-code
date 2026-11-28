#!/usr/bin/env python3
"""frame-extractor frozen-encoder extraction, with 0-based contiguous clip shards.

Local GPU callers MUST hold the outer intphys GPU lock; queue workers own
that lock already. This driver deliberately does not acquire a second lock.
SIGTERM finishes the current clip (including its atomic save), then exits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
SRC = Path(os.environ.get("PROBE_REPO", "probe_repo")) / "src"
MANIFEST = ROOT / "data/manifests/intphys_manifest_v1.csv"
FRAMES = ROOT / "data/intphys_frames"
LOGS = ROOT / "diffusion_encoder/logs/intphys"
PROTOCOL_KEYS = (
    "layers", "sigmas", "T_prime", "source_indices", "resolution",
    "pooling_version", "model", "dim",
)
CACHE_SHAPE = (65, 384, 384, 3)


def json_value(value):
    """Normalize numpy scalars, tuples and paths without clip-specific data."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_json(value):
    return json.dumps(json_value(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def make_protocol(metadata):
    missing = set(PROTOCOL_KEYS) - set(metadata)
    if missing:
        raise ValueError(f"encoder metadata missing {sorted(missing)}")
    protocol = json_value({key: metadata[key] for key in PROTOCOL_KEYS})
    if not protocol["layers"] or protocol["sigmas"] != ["t0"]:
        raise ValueError("T04 requires nonempty layers and sigmas=['t0']")
    if protocol["T_prime"] != 32 or int(protocol["dim"]) < 1:
        raise ValueError("T04 requires T_prime=32 and a positive dim")
    indices = np.asarray(protocol["source_indices"])
    if (indices.ndim < 1 or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= 65)):
        raise ValueError("source_indices must contain integer cache indices 0..64")
    digest = hashlib.sha1(canonical_json(protocol).encode("utf-8")).hexdigest()[:12]
    return protocol, digest


def parse_shard(text):
    try:
        k, n = map(int, text.split("/"))
        if n < 1 or not 0 <= k < n:
            raise ValueError
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("shard must be 0-based k/n, with 0 <= k < n")
    return k, n


def boolean(text):
    value = str(text).strip().lower()
    if value in {"true", "1"}:
        return True
    if value in {"false", "0"}:
        return False
    raise ValueError(f"invalid manifest in_train value: {text!r}")


def safe_id(text):
    if not text or text in {".", ".."} or Path(text).name != text or "\\" in text:
        raise ValueError(f"invalid clip/row id: {text!r}")
    return text


def read_manifest(path=MANIFEST):
    """Require the frozen interface and verify its manifest MD5 independently."""
    content = path.read_bytes()
    digest = hashlib.md5(content).hexdigest()
    marker = path.parent / "INTERFACE_READY"
    ready = marker.read_text().strip().split()
    if not ready or ready[0] != digest:
        raise ValueError(f"INTERFACE_READY does not match manifest MD5 {digest}")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    required = {"clip_id", "dataset", "subset", "quad_id", "label", "in_train"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"manifest missing {sorted(required - set(reader.fieldnames or []))}")
    rows = list(reader)
    seen = set()
    for row in rows:
        clip = safe_id(row["clip_id"])
        if clip in seen:
            raise ValueError(f"duplicate manifest clip_id {clip}")
        seen.add(clip)
        row["in_train"] = boolean(row["in_train"])
        if row["subset"].lower() == "debug" and row["in_train"]:
            raise ValueError(f"Debug clip incorrectly marked in_train: {clip}")
    return rows, digest


def requested_clips(text):
    if "," in text or "\n" in text:
        content = text
    else:
        path = Path(text).expanduser()
        try:
            is_file = path.is_file()
        except OSError:
            is_file = False
        content = path.read_text() if is_file else text
    clips = [v.strip() for line in content.splitlines() for v in line.split(",")
             if v.strip() and not v.strip().startswith("#")]
    if clips and clips[0] == "clip_id":
        clips = clips[1:]
    if not clips or len(clips) != len(set(clips)):
        raise ValueError("--clips must contain a nonempty, unique list of clip ids")
    return [safe_id(clip) for clip in clips]


def select_rows(rows, shard=(0, 1), clips=None, select_s0=False, limit=None,
                debug_only=False):
    if debug_only:
        eligible = [r for r in rows if r["dataset"] == "intphys2"
                    and r["subset"].lower() == "debug" and not r["in_train"]]
    else:
        eligible = [r for r in rows if r["in_train"] and r["subset"].lower() != "debug"]
    if select_s0:
        if debug_only:
            raise ValueError("--select-s0 is defined for main training clips only")
        selected = []
        for dataset in ("intphys2", "intphys_dev"):
            candidates = [r for r in eligible if r["dataset"] == dataset]
            if not candidates:
                raise ValueError(f"S0 has no eligible {dataset} clips")
            quad = min(r["quad_id"] for r in candidates)
            group = sorted((r for r in candidates if r["quad_id"] == quad),
                           key=lambda r: r["clip_id"])
            if len(group) != 4 or sorted(int(r["label"]) for r in group) != [0, 0, 1, 1]:
                raise ValueError(f"S0 quadruplet {quad} is not four clips with 2+2 labels")
            selected.extend(group)
        eligible = selected
    if clips is not None:
        by_id = {r["clip_id"]: r for r in eligible}
        unknown = set(clips) - set(by_id)
        if unknown:
            raise ValueError(f"unknown or ineligible requested clips: {sorted(unknown)}")
        eligible = [by_id[clip] for clip in clips]
    k, n = shard
    selected = eligible[k * len(eligible) // n:(k + 1) * len(eligible) // n]
    return selected if limit is None else selected[:limit]


def read_sidecar(path):
    candidates = (path.with_suffix(".json"), Path(str(path) + ".json"),
                  path.with_suffix(".npz"), Path(str(path) + ".npz"))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if candidate.suffix == ".json":
            metadata = json.loads(candidate.read_text())
        else:
            with np.load(candidate, allow_pickle=False) as payload:
                if "meta_json" in payload:
                    metadata = json.loads(str(payload["meta_json"].item()))
                elif "source_indices" in payload:
                    metadata = {"source_indices": payload["source_indices"].tolist()}
                else:
                    raise ValueError(f"missing source_indices in {candidate}")
        indices = np.asarray(metadata.get("source_indices"))
        if (indices.shape != (65,) or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(np.diff(indices) < 0)):
            raise ValueError(f"invalid original-video source_indices in {candidate}")
        if metadata.get("color_space", "RGB") != "RGB":
            raise ValueError(f"cache is not RGB: {candidate}")
        return metadata, candidate
    raise FileNotFoundError(f"cache source-index sidecar missing for {path}")


def expected_shapes(protocol):
    l, s, t, d = (len(protocol["layers"]), len(protocol["sigmas"]),
                  int(protocol["T_prime"]), int(protocol["dim"]))
    return {"feat_global": (l, s, t, d), "feat_grid4": (l, s, t, 16, d)}


def validate_features(features, protocol):
    for key, shape in expected_shapes(protocol).items():
        array = features[key]
        if array.dtype != np.float16 or array.shape != shape:
            raise ValueError(f"{key}: expected float16 {shape}, got {array.dtype} {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{key}: NaN or Inf")


def check_existing(path, protocol, protocol_hash):
    if not path.exists():
        return False, "absent"
    try:
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["meta_json"].item()))
            if metadata.get("protocol_hash") != protocol_hash:
                return False, "protocol_hash mismatch"
            stored, stored_hash = make_protocol(metadata)
            if stored_hash != protocol_hash or stored != protocol:
                return False, "stored protocol mismatch"
            validate_features(payload, protocol)
        return True, "validated"
    except Exception as error:
        return False, f"invalid existing file: {type(error).__name__}: {error}"


def atomic_save(path, features, metadata):
    tmp = Path(str(path) + ".tmp")
    try:
        with tmp.open("wb") as file:
            np.savez(file, feat_global=features["feat_global"],
                     feat_grid4=features["feat_grid4"], meta_json=canonical_json(metadata))
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def nvidia_query(fields, query="gpu"):
    result = subprocess.run(["nvidia-smi", f"--query-{query}={fields}",
                             "--format=csv,noheader,nounits"], capture_output=True,
                            text=True, check=True, timeout=15)
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def cuda_uuid(torch, device):
    """Map a logical CUDA device to UUID, never to an nvidia-smi index."""
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", ""))
    if uuid.startswith(("GPU-", "MIG-")):
        return uuid
    records = nvidia_query("pid,gpu_uuid", "compute-apps")
    matches = {r[1].strip() for r in records if len(r) == 2 and r[0].strip() == str(os.getpid())}
    if len(matches) == 1:
        return matches.pop()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    index = torch.device(device).index or 0
    if index < len(visible) and visible[index].strip().startswith(("GPU-", "MIG-")):
        return visible[index].strip()
    raise RuntimeError(f"cannot unambiguously map CUDA device {device} to GPU UUID")


def temperature(uuid):
    for record in nvidia_query("uuid,temperature.gpu"):
        if len(record) == 2 and record[0].strip() == uuid:
            return int(record[1])
    raise RuntimeError(f"no temperature for CUDA UUID {uuid}")


class Logger:
    def __init__(self, path):
        self.file = path.open("a", buffering=1)

    def __call__(self, event, **fields):
        record = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "event": event, "pid": os.getpid(), **fields}
        line = canonical_json(record)
        print(line, flush=True)
        self.file.write(line + "\n")

    def close(self):
        self.file.close()


def run(args):
    start = time.perf_counter()
    rows, manifest_md5 = read_manifest()
    rows = select_rows(rows, args.shard, requested_clips(args.clips) if args.clips else None,
                       args.select_s0, args.limit, args.debug_only)
    group = "debug" if args.debug_only else args.group
    if not args.debug_only and group != "main":
        raise ValueError("--group debug requires --debug-only")
    if args.list_clips:
        print("\n".join(r["clip_id"] for r in rows))
        return 0
    safe_id(args.row)
    shard_name = f"{args.shard[0]}of{args.shard[1]}"
    logdir = LOGS / "T04"
    piddir = LOGS / "pids"
    logdir.mkdir(parents=True, exist_ok=True)
    piddir.mkdir(parents=True, exist_ok=True)
    log = Logger(logdir / f"{args.row}_{shard_name}.jsonl")
    pidpath = piddir / f"{args.row}_{shard_name}.pid"
    pidpath.write_text(str(os.getpid()) + "\n")
    stopping = False

    def stop_after_clip(signum, frame):
        nonlocal stopping
        stopping = True

    old_handler = signal.signal(signal.SIGTERM, stop_after_clip)
    encoder = None
    completed = skipped = 0
    try:
        log("startup", row=args.row, group=group, shard=list(args.shard),
            shard_indexing="0-based contiguous", selected_clips=[r["clip_id"] for r in rows],
            manifest_md5=manifest_md5, device=args.device,
            outer_gpu_lock_required=True)
        if not rows:
            log("finished", completed=0, skipped=0, total_s=time.perf_counter() - start)
            return 0
        sys.path.insert(0, str(SRC))
        import torch
        torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "2"))))
        from mass_probe.intphys.frame_io import ROWS, FIRST_BATCH, build_encoder
        if args.row not in ROWS:
            raise ValueError(f"unknown T04 row {args.row!r}; supported: {list(ROWS)}")
        is_cuda = torch.device(args.device).type == "cuda"
        if is_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        log("import_selfcheck", torch_version=torch.__version__,
            adapter="mass_probe.intphys.frame_io", supported_rows=list(ROWS),
            first_batch=list(FIRST_BATCH), threads=torch.get_num_threads())
        load_start = time.perf_counter()
        encoder = build_encoder(args.row, device=args.device)
        if not callable(getattr(encoder, "encode", None)) or not callable(getattr(encoder, "close", None)):
            raise TypeError("encoder must provide encode() and close()")
        if is_cuda:
            torch.cuda.synchronize(args.device)
        protocol, protocol_hash = make_protocol(encoder.metadata)
        log("protocol", protocol=protocol, protocol_hash=protocol_hash,
            model_load_s=time.perf_counter() - load_start)
        uuid = None
        if is_cuda:
            try:
                uuid = cuda_uuid(torch, args.device)
                log("cuda_uuid", cuda_uuid=uuid)
            except Exception as error:
                raise RuntimeError(f"CUDA UUID mapping failed: {error}") from error
        outdir = ROOT / "features/intphys" / args.row / group
        outdir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            if stopping:
                break
            clip_start = time.perf_counter()
            clip = row["clip_id"]
            path = outdir / f"{clip}.npz"
            valid, reason = check_existing(path, protocol, protocol_hash)
            if valid:
                skipped += 1
                log("clip_skipped", clip_id=clip, protocol_hash=protocol_hash,
                    total_s=time.perf_counter() - clip_start, reason=reason)
                continue
            log("clip_start", clip_id=clip, existing_status=reason)
            cache = FRAMES / f"{clip}.npy"
            sidecar, sidecar_path = read_sidecar(cache)
            rgb = np.load(cache, mmap_mode="r", allow_pickle=False)
            if rgb.shape != CACHE_SHAPE or rgb.dtype != np.uint8:
                raise ValueError(f"{clip}: expected uint8 RGB cache {CACHE_SHAPE}, got {rgb.shape} {rgb.dtype}")
            if sidecar.get("clip_id", clip) != clip:
                raise ValueError(f"{clip}: sidecar clip_id mismatch")
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(args.device)
                torch.cuda.synchronize(args.device)
            forward_start = time.perf_counter()
            with torch.inference_mode():
                features = encoder.encode(rgb)
            if is_cuda:
                torch.cuda.synchronize(args.device)
            forward_s = time.perf_counter() - forward_start
            validate_features(features, protocol)
            peak_allocated = torch.cuda.max_memory_allocated(args.device) if is_cuda else 0
            peak_reserved = torch.cuda.max_memory_reserved(args.device) if is_cuda else 0
            original = np.asarray(sidecar["source_indices"])
            metadata = {**json_value(encoder.metadata), **protocol,
                        "protocol_hash": protocol_hash, "T'": protocol["T_prime"],
                        "dtype": "float16", "row": args.row, "group": group,
                        "clip_id": clip, "clip": row, "manifest_md5": manifest_md5,
                        "cache_indices": protocol["source_indices"],
                        "original_source_indices": original.tolist(),
                        "input_original_source_indices": original[np.asarray(protocol["source_indices"])].tolist(),
                        "frame_cache_sidecar": json_value(sidecar),
                        "frame_cache_sidecar_path": str(sidecar_path)}
            write_start = time.perf_counter()
            atomic_save(path, features, metadata)
            write_s = time.perf_counter() - write_start
            completed += 1
            log("clip_done", clip_id=clip, forward_s=forward_s, write_s=write_s,
                first_forward=(completed == 1),
                total_s=time.perf_counter() - clip_start,
                peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                protocol_hash=protocol_hash,
                shapes={k: list(features[k].shape) for k in expected_shapes(protocol)},
                output=str(path), cuda_uuid=uuid)
            del features, rgb
            if is_cuda:
                temp = temperature(uuid)
                log("temperature", clip_id=clip, cuda_uuid=uuid, temperature_c=temp)
                if temp >= int(os.environ.get("THERMAL_PAUSE_C", "85")):
                    log("cooldown", clip_id=clip, cuda_uuid=uuid, temperature_c=temp, sleep_s=60)
                    time.sleep(60)
        log("finished", completed=completed, skipped=skipped,
            selected=len(rows), terminated=stopping, protocol_hash=protocol_hash,
            total_s=time.perf_counter() - start)
        return 0
    except Exception as error:
        log("failed", error_type=type(error).__name__, error=str(error),
            traceback=traceback.format_exc(), total_s=time.perf_counter() - start)
        return 1
    finally:
        try:
            if encoder is not None:
                encoder.close()
        finally:
            signal.signal(signal.SIGTERM, old_handler)
            if pidpath.exists() and pidpath.read_text().strip() == str(os.getpid()):
                pidpath.unlink()
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True)
    parser.add_argument("--shard", type=parse_shard, default=(0, 1),
                        help="0-based contiguous k/n (default: 0/1)")
    parser.add_argument("--group", choices=("main", "debug"), default="main")
    parser.add_argument("--limit", type=int, help="maximum clips after selection and sharding")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--clips", help="comma-separated clip ids or a text file path")
    selection.add_argument("--select-s0", action="store_true",
                           help="first in_train IntPhys2 quad + first dev quad (8 clips)")
    parser.add_argument("--debug-only", action="store_true",
                        help="only excluded IntPhys2 Debug clips; always writes group=debug")
    parser.add_argument("--device", default="cuda:0", help="logical device; CUDA_VISIBLE_DEVICES stays untouched")
    parser.add_argument("--list-clips", action="store_true", help="list selected ids without importing/loading models")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        return run(args)
    except Exception as error:
        print(f"T04 preflight failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
