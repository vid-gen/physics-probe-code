#!/usr/bin/env python3
"""SSv2 extra rows : SSv2 collision features for the per-frame image rows DINOv3-L/16 and VGGT-1B.

Protocol = the per-frame protocol these two rows use everywhere else (IntPhys frame-extractor frame_io.ImageEncoder, Genesis image-encoder extractor):
  model build      probe_repo/scripts/genesis/image-encoder extractor/ei2_core.build(model) -> v2_fair registry extractor
                   (normalisation, candidate layers spec.positions, precision, resize = v2_fair, unchanged)
  candidate layers DINOv3-L: L06,L12,L18,L24 (norm(hidden_states[l]));  VGGT: enc + aggregator L06,L12,L18,L24
                   (frame+global attention concat, 2048-d; enc 1024-d zero-padded to 2048 as in frame-extractor)
  input            SSv2 frames32 cache (the same (32,384,384,3) uint8 cache as the video-encoder rows of VID §8),
                   every one of the 32 frames encoded independently (batch 1), resized 384 -> model side
                   (DINOv3 384 identity, VGGT 518) by ei2_core.frames_to_input
  pooling          frame_io.pool_time (spatial mean, fp32) and frame_io.pool_grid4 (exact-area 4x4, row-major) -> fp16
Output OUTPUT_ROOT/features/ssv2/<row>/<id>.npz: feat_global (L,1,32,D), feat_grid4 (L,1,32,16,D), meta_json(protocol_hash)
  -> readable by ssv2_collision_probe/code/readout/features.py (same format as VID §8 rows; T'=32 like VideoPrism).
Idempotent per clip, atomic writes, shards k/n over the 2320 ids of splits.csv (labels never read).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
T = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
CO = Path(os.environ.get("PROBE_REPO", "probe_repo"))
SP = Path(os.environ.get("SSV2_PROJECT_ROOT", "."))
FRAMES = SP / "data/frames32"
SPLITS = SP / "data/splits.csv"
OUT_ROOT = T / "features/ssv2"
VGGT_SRC = Path(os.environ.get("VGGT_SRC", "third_party/vggt_a288dd0"))
MODELS = {"dinov3_vitl16_frame": "dinov3_vitl16", "vggt_1b_frame": "vggt_1b"}
STOP = False


def _stop(*_):
    global STOP
    STOP = True


def emit(event, **kw):
    print(json.dumps(dict(event=event, time=time.strftime("%H:%M:%S"), **kw), default=str), flush=True)


def load_module(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, choices=sorted(MODELS))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    import numpy as np
    with SPLITS.open(newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    assert len(ids) == 2320 and len(set(ids)) == 2320
    k, n = map(int, a.shard.split("/"))
    ids = ids[k * len(ids) // n:(k + 1) * len(ids) // n]
    if a.limit:
        ids = ids[:a.limit]
    out = OUT_ROOT / a.row
    model = MODELS[a.row]

    sys.path.insert(0, str(CO / "src"))
    sys.path.append(str(VGGT_SRC))
    os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    core = load_module(CO / "scripts/genesis/E-I2/ei2_core.py", "_c_ssv2_ei2_core")
    from mass_probe.intphys.frame_io import IMAGE_DIMS, POOL_VERSION, pool_grid4, pool_time
    spec0 = core.get_spec(model)
    layers = list(spec0.positions)
    dims = {p: IMAGE_DIMS[model] for p in layers}
    if model == "vggt_1b":
        dims["enc"] = 1024
    D = max(dims.values())
    proto = dict(version="ssv2-frame-C-v1", experiment="ssv2_collision", row=a.row, registry_model=model,
                 layers=layers, layer_dims=dims, dim=D, sigmas=[], sigma_axis="singleton; no noise/sigma",
                 input_frames=32, cache_shape=[32, 384, 384, 3], frames_source=str(FRAMES),
                 model_side=core.GEOM[model]["side"], resize=spec0.resize, frames_per_forward=1,
                 pooling_version=POOL_VERSION, dtype="float16",
                 padding="zero channels to maximum layer dimension; no spatial padding")
    digest = hashlib.sha256(json.dumps(proto, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()

    def complete(p):
        if not p.exists():
            return False
        try:
            with np.load(p, allow_pickle=False) as z:
                m = json.loads(str(z["meta_json"]))
                return (m["protocol_hash"] == digest and z["feat_global"].shape == (len(layers), 1, 32, D)
                        and z["feat_grid4"].shape == (len(layers), 1, 32, 16, D))
        except Exception:
            return False

    pending = [i for i in ids if not complete(out / f"{i}.npz")]
    emit("START", row=a.row, shard=a.shard, selected=len(ids), pending=len(pending), protocol_hash=digest)
    if a.check_only:
        emit("CHECK", passed=not pending, n_missing=len(pending), first=pending[:5])
        return int(bool(pending))
    if not pending:
        emit("COMPLETE", skipped=len(ids))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, _stop)
    t0 = time.perf_counter()
    spec, ext = core.build(model, device=a.device)
    assert list(spec.positions) == layers
    emit("MODEL_READY", load_s=time.perf_counter() - t0)
    dev = torch.device(a.device)
    for n_done, ident in enumerate(pending):
        if STOP:
            break
        t1 = time.perf_counter()
        raw = np.load(FRAMES / f"{ident}.npy", allow_pickle=False)
        assert raw.shape == (32, 384, 384, 3) and raw.dtype == np.uint8, (ident, raw.shape)
        g = np.zeros((len(layers), 1, 32, D), np.float16)
        q = np.zeros((len(layers), 1, 32, 16, D), np.float16)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        with torch.inference_mode():
            for t in range(32):
                x = core.frames_to_input(raw, [t], spec).to(dev, torch.float32)
                maps = ext.extract(x)
                for li, pos in enumerate(layers):
                    z = maps.pop(pos)
                    if z.ndim != 4 or z.shape[0] != 1 or z.shape[-1] != dims[pos]:
                        raise ValueError(f"{pos}: unexpected map {tuple(z.shape)}")
                    gg = pool_time(z).cpu().numpy()
                    cc = pool_grid4(z).cpu().numpy()
                    if not (np.isfinite(gg).all() and np.isfinite(cc).all()):
                        raise ValueError(f"nonfinite {ident} {pos} t={t}")
                    w = gg.shape[-1]
                    g[li, 0, t, :w] = gg[0]
                    q[li, 0, t, :, :w] = cc[0]
                del maps, x
        meta = dict(protocol=proto, protocol_hash=digest, row=a.row, id=ident, layers=layers, sigmas=[],
                    cache_rgb_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                    splits_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
                    measurement=dict(seconds=time.perf_counter() - t1,
                                     peak_allocated_GiB=(torch.cuda.max_memory_allocated(dev) / 2**30
                                                         if dev.type == "cuda" else None)))
        tmp = out / f"{ident}.npz.tmp.{os.getpid()}"
        with tmp.open("wb") as f:
            np.savez(f, feat_global=g, feat_grid4=q, meta_json=np.array(json.dumps(meta, sort_keys=True)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out / f"{ident}.npz")
        if n_done < 3 or n_done % 100 == 0:
            emit("CLIP", id=ident, n=n_done + 1, of=len(pending), **meta["measurement"])
    if STOP:
        emit("STOPPED")
        return 143
    emit("COMPLETE", extracted=len(pending))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
