#!/usr/bin/env python3
"""Full source decoding and fixed-length RGB caches for the collision probe.

manifest/crosscheck use base Python with the read-only PyAV dependencies;
frames/audit/_cv2check use diffusion_encoder Python. No GPU is used.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

PROJECT = Path(__file__).resolve().parents[2]
PYAV_DEPS = Path(os.environ.get("DATA_ROOT", ".")) / "ssv2/physics_review_20261013/.deps"
CV2_PYTHON = Path.home() / "miniforge3/envs/diffusion_encoder/bin/python"
MANIFEST_FIELDS = ["id", "set", "frames", "fps", "duration", "width", "height",
                   "codec", "bytes", "sha256", "decode_ok"]
SEED = 20261015


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(path, rows):
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids) or any(not i.isdecimal() for i in ids):
        raise ValueError(f"Empty, duplicate, or invalid IDs in {path}")
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def av_decode(path):
    if str(PYAV_DEPS) not in sys.path:
        sys.path.insert(0, str(PYAV_DEPS))
    import av
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("Expected exactly one video stream")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        fps = float(stream.average_rate) if stream.average_rate else None
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else float(container.duration / av.time_base) if container.duration is not None
                    else None)
        codec = stream.codec_context.name
        count, width, height = 0, None, None
        for frame in container.decode(stream):
            if count == 0:
                width, height = frame.width, frame.height
            if (frame.width, frame.height) != (width, height):
                raise ValueError("Source dimensions changed during decode")
            count += 1
        if count == 0:
            raise ValueError("Video decoded zero frames")
        return {"frames": count, "fps": fps, "duration": duration,
                "width": width, "height": height, "codec": codec}


def manifest_one(item):
    data_dir, source = item
    path = Path(data_dir) / "webm" / (source["id"] + ".webm")
    row = dict.fromkeys(MANIFEST_FIELDS, "")
    row.update(id=source["id"], set=source["set"], decode_ok=False)
    try:
        row.update(bytes=path.stat().st_size, sha256=sha256(path))
        row.update(av_decode(path))
        row["decode_ok"] = True
        return row, None
    except Exception as error:
        return row, f"{type(error).__name__}: {error}"


def run_workers(function, items, workers):
    started = last_progress = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for completed, result in enumerate(pool.map(function, items, chunksize=1), start=1):
            results.append(result)
            now = time.monotonic()
            if completed % 200 == 0 or now - last_progress >= 60 or completed == len(items):
                print(f"{function.__name__}: {completed}/{len(items)} completed, "
                      f"{now - started:.1f}s elapsed", file=sys.stderr, flush=True)
                last_progress = now
    return results


def manifest(args):
    started = time.monotonic()
    sources = read_csv(args.data_dir / "splits.csv")
    results = run_workers(manifest_one, [(str(args.data_dir), row) for row in sources], args.workers)
    rows = [row for row, _ in results]
    errors = {row["id"]: error for row, error in results if error}
    successful = [row for row in rows if row["decode_ok"]]
    anomalies = {
        "fps_not_12": [r["id"] for r in successful if r["fps"] is None or not math.isclose(r["fps"], 12, abs_tol=1e-9)],
        "frames_lt_16": [r["id"] for r in successful if r["frames"] < 16],
        "decode_failed": list(errors),
    }
    summary = {"total": len(rows), "decode_ok": len(successful), "errors": errors,
               "anomalies": anomalies, "frames_distribution": dict(Counter(str(r["frames"]) for r in successful)),
               "width_distribution": dict(Counter(str(r["width"]) for r in successful)),
               "height_distribution": dict(Counter(str(r["height"]) for r in successful)),
               "fps_distribution": dict(Counter(str(r["fps"]) for r in successful)),
               "workers": args.workers, "decoder_threads": 1,
               "seconds": time.monotonic() - started}
    atomic_csv(args.data_dir / "manifest.csv", rows)
    atomic_json(args.data_dir / "manifest_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(errors))


def load_manifest(data_dir):
    sources = read_csv(data_dir / "splits.csv")
    rows = read_csv(data_dir / "manifest.csv")
    by_id = {row["id"]: row for row in rows}
    if set(by_id) != {row["id"] for row in sources}:
        raise ValueError("Manifest IDs do not exactly match splits.csv")
    ordered = []
    for source in sources:
        row = by_id[source["id"]]
        if row["set"] != source["set"] or row["decode_ok"].lower() != "true":
            raise ValueError(f"Invalid manifest row: {source['id']}")
        ordered.append(row)
    return ordered


def cv2_decode(path, retain=False):
    import cv2
    cv2.setNumThreads(1)
    if not hasattr(cv2, "CAP_PROP_N_THREADS"):
        raise RuntimeError("cv2 lacks CAP_PROP_N_THREADS; cannot enforce single decoder thread")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        if int(capture.get(cv2.CAP_PROP_N_THREADS)) != 1:
            raise RuntimeError("FFmpeg did not accept one decoder thread")
        count, width, height = 0, None, None
        decoded = []
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            if count == 0:
                width, height = w, h
            if (w, h) != (width, height):
                raise ValueError("Source dimensions changed during cv2 decode")
            if retain:
                decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            count += 1
        if count == 0:
            raise ValueError("cv2 decoded zero frames")
        return {"frames": count, "width": width, "height": height}, decoded
    finally:
        capture.release()


def atomic_npy(path, array):
    import numpy as np
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def frames_one(item):
    import cv2
    import numpy as np
    data_dir, row = item
    data_dir = Path(data_dir)
    started = time.monotonic()
    try:
        path = data_dir / "webm" / (row["id"] + ".webm")
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError("Source size differs from manifest")
        metadata, decoded = cv2_decode(path, retain=True)
        for key in ("frames", "width", "height"):
            if metadata[key] != int(row[key]):
                raise ValueError(f"cv2 {key}={metadata[key]} != manifest {row[key]}")
        source_frames = metadata["frames"]
        output_bytes = 0
        for target in (33, 32):
            indices = np.rint(np.linspace(0, source_frames - 1, target)).astype(np.int64)
            array = np.stack([cv2.resize(decoded[int(i)], (384, 384), interpolation=cv2.INTER_AREA)
                              for i in indices])
            assert array.dtype == np.uint8 and array.shape == (target, 384, 384, 3)
            directory = data_dir / f"frames{target}"
            npy = directory / (row["id"] + ".npy")
            atomic_npy(npy, array)
            atomic_json(directory / (row["id"] + ".json"), {
                "id": row["id"], "source_frames": source_frames,
                "indices": indices.tolist(), "original_width": metadata["width"],
                "original_height": metadata["height"], "target_frames": target,
                "shape": list(array.shape), "dtype": "uint8", "color": "RGB",
                "resize": "INTER_AREA", "crop": False, "source_sha256": row["sha256"],
                "sampling": "rint(linspace(0, source_frames-1, target_frames))",
            })
            output_bytes += npy.stat().st_size
        return {"id": row["id"], "ok": True, "source_frames": source_frames,
                "npy_bytes": output_bytes, "seconds": time.monotonic() - started}
    except Exception as error:
        return {"id": row["id"], "ok": False, "error": f"{type(error).__name__}: {error}",
                "seconds": time.monotonic() - started}


def file_counts(data_dir):
    return {str(target): {"npy": len(list((data_dir / f"frames{target}").glob("*.npy"))),
                          "json": len(list((data_dir / f"frames{target}").glob("*.json")))}
            for target in (33, 32)}


def frames(args):
    started = time.monotonic()
    rows = load_manifest(args.data_dir)
    for target in (33, 32):
        (args.data_dir / f"frames{target}").mkdir(parents=True, exist_ok=True)
    results = run_workers(frames_one, [(str(args.data_dir), row) for row in rows], args.workers)
    counts = file_counts(args.data_dir)
    failed = [r for r in results if not r["ok"]]
    counts_ok = all(c == {"npy": len(rows), "json": len(rows)} for c in counts.values())
    summary = {"total": len(rows), "completed": len(rows) - len(failed), "failed": failed,
               "file_counts": counts, "counts_ok": counts_ok,
               "npy_bytes": sum(r.get("npy_bytes", 0) for r in results),
               "source_frames_distribution": dict(Counter(str(r["source_frames"]) for r in results if r["ok"])),
               "per_video_seconds": {r["id"]: r["seconds"] for r in results},
               "workers": args.workers, "decoder_threads": 1, "cv2_threads": 1,
               "seconds": time.monotonic() - started}
    atomic_json(args.data_dir / "frames_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_video_seconds"}, ensure_ascii=False))
    return int(bool(failed) or not counts_ok)


def audit_one(item):
    import numpy as np
    data_dir, row = item
    data_dir = Path(data_dir)
    try:
        sizes = {}
        for target in (33, 32):
            path = data_dir / f"frames{target}" / (row["id"] + ".npy")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            assert array.dtype == np.uint8 and array.shape == (target, 384, 384, 3)
            with path.with_suffix(".json").open(encoding="utf-8") as handle:
                sidecar = json.load(handle)
            indices = np.rint(np.linspace(0, int(row["frames"]) - 1, target)).astype(np.int64).tolist()
            expected = {"id": row["id"], "source_frames": int(row["frames"]), "indices": indices,
                        "original_width": int(row["width"]), "original_height": int(row["height"]),
                        "target_frames": target, "shape": [target, 384, 384, 3], "dtype": "uint8",
                        "color": "RGB", "resize": "INTER_AREA", "crop": False,
                        "source_sha256": row["sha256"]}
            for key, value in expected.items():
                if sidecar.get(key) != value:
                    raise ValueError(f"frames{target} sidecar mismatch: {key}")
            sizes[str(target)] = path.stat().st_size + path.with_suffix(".json").stat().st_size
            del array
        return {"id": row["id"], "ok": True, "bytes": sizes}
    except Exception as error:
        return {"id": row["id"], "ok": False, "error": f"{type(error).__name__}: {error}"}


def audit(args):
    started = time.monotonic()
    rows = load_manifest(args.data_dir)
    results = run_workers(audit_one, [(str(args.data_dir), row) for row in rows], args.workers)
    expected_ids = {row["id"] for row in rows}
    inventory_errors = []
    for target in (33, 32):
        for extension in ("npy", "json"):
            actual = {p.stem for p in (args.data_dir / f"frames{target}").glob(f"*.{extension}")}
            if actual != expected_ids:
                inventory_errors.append({"target": target, "extension": extension,
                                         "missing": sorted(expected_ids - actual),
                                         "extra": sorted(actual - expected_ids)})
    failed = [r for r in results if not r["ok"]]
    summary = {"total": len(rows), "passed": len(rows) - len(failed), "failed": failed,
               "file_counts": file_counts(args.data_dir), "inventory_errors": inventory_errors,
               "cache_bytes": sum(sum(r["bytes"].values()) for r in results if r["ok"]),
               "seconds": time.monotonic() - started}
    atomic_json(args.data_dir / "frames_audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(failed or inventory_errors))


def cv2check(args):
    results = []
    for video_id in args.ids:
        try:
            metadata, _ = cv2_decode(args.data_dir / "webm" / (video_id + ".webm"))
            results.append({"id": video_id, "ok": True, **metadata})
        except Exception as error:
            results.append({"id": video_id, "ok": False, "error": f"{type(error).__name__}: {error}"})
    print(json.dumps(results))
    return int(any(not r["ok"] for r in results))


def crosscheck(args):
    started = time.monotonic()
    rows = sorted(load_manifest(args.data_dir), key=lambda row: int(row["id"]))
    if len(rows) < 20:
        raise ValueError("crosscheck requires at least 20 videos")
    sampled = random.Random(SEED).sample(rows, 20)
    process = subprocess.run([str(args.cv2_python), str(Path(__file__).resolve()), "_cv2check",
                              "--data-dir", str(args.data_dir), "--ids", *[r["id"] for r in sampled]],
                             capture_output=True, text=True, env=os.environ.copy(), check=False)
    subprocess_error = None
    try:
        cv2_results = {r["id"]: r for r in json.loads(process.stdout)}
        if set(cv2_results) != {r["id"] for r in sampled}:
            raise ValueError("cv2 subprocess returned unexpected IDs")
    except Exception as error:
        cv2_results = {}
        subprocess_error = f"{type(error).__name__}: {error}; stdout={process.stdout}; stderr={process.stderr}"
    checks = []
    for row in sampled:
        result = {"id": row["id"], "ok": False}
        try:
            av_info = av_decode(args.data_dir / "webm" / (row["id"] + ".webm"))
            cv_info = cv2_results[row["id"]]
            if not cv_info["ok"]:
                raise ValueError(cv_info["error"])
            result.update(pyav=av_info, cv2=cv_info,
                          manifest={k: int(row[k]) for k in ("frames", "width", "height")})
            for key in ("frames", "width", "height"):
                if not av_info[key] == cv_info[key] == int(row[key]):
                    raise ValueError(f"PyAV/cv2/manifest {key} mismatch")
            result["sidecar_frames"] = {}
            for target in (33, 32):
                with (args.data_dir / f"frames{target}" / (row["id"] + ".json")).open(encoding="utf-8") as handle:
                    sidecar = json.load(handle)
                result["sidecar_frames"][str(target)] = sidecar["source_frames"]
                if sidecar["source_frames"] != av_info["frames"]:
                    raise ValueError(f"frames{target} sidecar frame count mismatch")
            result["ok"] = True
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        checks.append(result)
    passed = process.returncode == 0 and subprocess_error is None and all(r["ok"] for r in checks)
    summary = {"seed": SEED, "sample_size": 20, "passed": passed, "checks": checks,
               "cv2_subprocess_returncode": process.returncode,
               "cv2_subprocess_stderr": process.stderr, "subprocess_error": subprocess_error,
               "seconds": time.monotonic() - started}
    atomic_json(args.data_dir / "crosscheck.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return int(not passed)


def worker_count(value):
    count = int(value)
    if not 1 <= count <= 4:
        raise argparse.ArgumentTypeError("workers must be in 1..4")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("manifest", "frames", "crosscheck", "audit", "_cv2check"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=PROJECT / "data")
        sub.add_argument("--workers", type=worker_count, default=4)
        if name == "crosscheck":
            sub.add_argument("--cv2-python", type=Path, default=CV2_PYTHON)
        if name == "_cv2check":
            sub.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    handler = {"manifest": manifest, "frames": frames, "crosscheck": crosscheck,
               "audit": audit, "_cv2check": cv2check}[args.command]
    try:
        return handler(args)
    except Exception as error:
        report = {"command": args.command, "error": f"{type(error).__name__}: {error}", "passed": False}
        if args.command != "_cv2check":
            filename = {"manifest": "manifest_summary.json", "frames": "frames_summary.json",
                        "crosscheck": "crosscheck.json", "audit": "frames_audit.json"}[args.command]
            atomic_json(args.data_dir / filename, report)
        print(json.dumps(report, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
