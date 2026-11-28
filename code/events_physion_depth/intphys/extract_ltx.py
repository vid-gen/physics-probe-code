#!/usr/bin/env python3
"""LTX IntPhys / IntPhys2 cache-only extraction for ltx25_22b -- scripts/intphys/video-generator-extractor/{run_row.py, wan_adapter.py}
with only the model layer swapped (resumable at clip boundaries).

Unchanged from the wan row: manifest data/manifests/intphys_manifest_v1.csv (+ INTERFACE_READY md5 check),
clip selection (in_train / --debug, --s0 quads, --shard k/n contiguous blocks), 65-frame 384^2 cache
(mass_probe.intphys.video_io.load_video), sigma t0/t255/t671, K = 4 seeds 1000..1003 (frame-sequential, shared),
all-latent-frame joint forward, fp32 token K-mean BEFORE pooling, video_io.pool_time (per latent frame spatial mean)
and video_io.pool_grid4 (row-major 4x4 cells), fp16 storage, flow-velocity surprise MSE(pred, eps - x0) over C,H,W
per seed and latent frame (t0 = zero placeholder), atomic npz with meta_json, SIGTERM -> finish clip, exit 143.

LTX-specific: 48 layers (blocks.0..47), D = 4096, T' = 9 latent frames (65 = 1 + 8*8; latent 0 <-> cache frame 0,
latent k <-> cache frames 8k-7..8k), token grid 12 x 12 (grid4 cells of 3 x 3 tokens); RoPE fps = effective
fps of the 65-frame sampling (IntPhys2: fps_src * 64 / (n_frames_src - 1); IntPhys dev has no fps -> 24),
protocol §9.7.  video_io.protocol/validate hard-code T' = 17, so this file carries the same dict with T' = 9.
Output: C/features/intphys/ltx25_22b/main/<clip>.npz (readout reads T' from meta).
[release copy]
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = Path(os.environ.get("PROBE_REPO", "probe_repo")) / "scripts/h3_ltx25/ltx"
C = HERE.parents[2]
ROOT = C.parent.parent
T_OUT = Path(os.environ.get("OUTPUT_ROOT", "./outputs")) / "features/intphys2"
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
for p in (str(C / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

ROW = "ltx25_22b"
SIGMAS = ["t0", "t255", "t671"]
TIMESTEPS = (0, 255, 671)
N_IN = 65
SIZE = 384
POOL_VERSION = "time-spatial-mean_grid4-rowmajor_fp32-kmean-v1"
STOP = False


def stopping(signum, _frame):
    global STOP
    STOP = True
    print(f"SIGNAL {signum}: finish current clip then exit", flush=True)


def select(args):
    """= scripts/intphys/video-generator-extractor/run_row.py select()."""
    with args.manifest.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    if "in_train" not in all_rows[0]:
        raise ValueError("manifest must explicitly contain in_train")
    train = lambda r: r["in_train"].lower() in ("true", "1", "yes")
    rows = [r for r in all_rows if train(r) != args.debug]
    if args.s0:
        selected = []
        for dataset in ("intphys2", "intphys_dev"):
            first = next(r for r in rows if r["dataset"] == dataset)
            quad = [r for r in rows if r["dataset"] == dataset and r["quad_id"] == first["quad_id"]]
            if len(quad) != 4 or sorted(int(r["label"]) for r in quad) != [0, 0, 1, 1]:
                raise ValueError("S0 requires complete 2+2 quadruplets")
            selected.extend(quad)
        rows = selected
    if args.clips:
        ids = args.clips.split(",")
        subset = {r["clip_id"]: r for r in rows}
        if set(ids) - subset.keys():
            raise ValueError(f"unknown/ineligible clips: {set(ids) - subset.keys()}")
        rows = [r for r in rows if r["clip_id"] in ids]
    k, n = map(int, args.shard.split("/"))
    if not 0 <= k < n:
        raise ValueError("shard is zero-based k/n")
    rows = rows[k * len(rows) // n:(k + 1) * len(rows) // n]
    return rows[: args.limit] if args.limit else rows


def clip_fps(r: dict) -> float:
    try:
        f = float(r.get("fps_src") or "nan")
    except ValueError:
        f = float("nan")
    n = int(r["n_frames_src"])
    if not np.isfinite(f) or f <= 0 or n < 2:
        return 24.0
    return f * (N_IN - 1) / (n - 1)


def protocol(layers, t_lat: int, tiny: bool):
    p = dict(row=ROW, layers=list(layers), sigmas=list(SIGMAS), sigma_values=[int(s[1:]) / 1000 for s in SIGMAS],
             latent_frames=t_lat, **{"T'": t_lat}, resolution=[SIZE, SIZE], input_frames=N_IN,
             source_indices=list(range(N_IN)), source_indices_domain="65-frame cache",
             source_sampling="rint(linspace(0,n_frames_src-1,65))", pooling_version=POOL_VERSION,
             noise_seeds=[1000, 1001, 1002, 1003], surprise_reduction="mean squared error over C,H,W per latent frame",
             surprise_t0="zero placeholder, not measured", dtype="float16", adapter_version="S1-LTX-v1",
             temporal_groups="LTX causal VAE: latent0<->[0], latent k<->[8k-7..8k]",
             rope_fps="fps_src*64/(n_frames_src-1); 24 when fps_src missing (IntPhys dev)", tiny=bool(tiny))
    digest = hashlib.sha1(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    return p, digest


def validate(arrays, n_layers, n_sig, t_lat, dim):
    expected = {"feat_global": ((n_layers, n_sig, t_lat, dim), np.float16),
                "feat_grid4": ((n_layers, n_sig, t_lat, 16, dim), np.float16),
                "surprise": ((n_sig, 4, t_lat), np.float32)}
    for key, (shape, dtype) in expected.items():
        a = arrays[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"{key}: expected {shape}/{dtype}, got {a.shape}/{a.dtype}; finite={np.isfinite(a).all()}")
    if np.any(arrays["surprise"] < 0) or np.any(arrays["surprise"][0] != 0):
        raise ValueError("invalid MSE or t0 placeholder")


def complete(path, digest, n_layers, n_sig, t_lat, dim):
    import zipfile

    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            if meta["protocol_hash"] != digest:
                return False
            validate(data, n_layers, n_sig, t_lat, dim)
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


class Adapter:
    """ltx25 counterpart of video-generator-extractor wan_adapter.Adapter (same extract() contract, T' = 9)."""

    def __init__(self, device: str, tiny: bool):
        import ltx25_core as LC

        self.LC = LC
        self.core = LC.LTXVideoCore(device=device, blocks=None, tiny=tiny)
        self.layers = [f"blocks.{i}" for i in range(self.core.n_blocks)]
        self.sigmas = list(SIGMAS)
        self.dim = self.core.hidden_dim
        self.t_lat = LC.latent_num_frames(N_IN)
        self.device = self.core.device

    @torch.no_grad()
    def extract(self, x01: torch.Tensor, fps: float):
        from mass_probe.intphys.video_io import pool_grid4, pool_time

        if tuple(x01.shape) != (N_IN, 3, SIZE, SIZE):
            raise ValueError(f"x01 shape {tuple(x01.shape)}")
        core = self.core
        video = x01.permute(1, 0, 2, 3)[None].to(self.device, torch.float32) * 2.0 - 1.0
        lat = core.encode_video(video)
        del video
        eps = core.noise_video(tuple(lat.shape[1:]))
        L, nS, F = len(self.layers), len(SIGMAS), self.t_lat
        gf = np.empty((L, nS, F, self.dim), np.float16)
        gg = np.empty((L, nS, F, 16, self.dim), np.float16)
        surprise = np.zeros((nS, 4, F), np.float32)
        _b, _c, f, h, w = lat.shape
        for si, t in enumerate(TIMESTEPS):
            s = t / 1000.0
            x_in = lat if t == 0 else core.add_noise(lat, eps, s)
            toks = core.forward_tokens(x_in.contiguous(), s, fps=fps)
            v = core.last_velocity
            if t > 0:
                surprise[si] = (v - (eps - lat)).square().mean(dim=(1, 3, 4)).cpu().numpy()
            del v, x_in
            core.last_velocity = None
            for li in range(L):
                raw = toks.pop(li)
                exp_n = 1 if t == 0 else 4
                if tuple(raw.shape) != (exp_n, f * h * w, self.dim):
                    raise ValueError(f"block {li} token shape {tuple(raw.shape)}")
                z = raw.float().mean(dim=0).reshape(f, h, w, self.dim)
                del raw
                gf[li, si] = pool_time(z).to("cpu", torch.float16).numpy()
                gg[li, si] = pool_grid4(z).to("cpu", torch.float16).numpy()
                del z
            if toks:
                raise ValueError(f"unexpected token blocks {list(toks)}")
        return {"feat_global": gf, "feat_grid4": gg, "surprise": surprise}

    def describe(self):
        d = self.core.describe()
        d.update(row=ROW, layers=self.layers, sigmas=self.sigmas, dim=self.dim, input_shape=[N_IN, 3, SIZE, SIZE],
                 latent_shape=[1, 128, self.t_lat, SIZE // 32, SIZE // 32],
                 temporal_groups=self.LC.latent_frame_groups(N_IN), timesteps=list(TIMESTEPS),
                 pooling="fp32 token K mean, then per-latent-frame global and row-major 4x4 cell means; save fp16",
                 surprise="fp32 MSE(pred_velocity, epsilon-x0), mean over channels/height/width; [sigma,seed,latent_frame]",
                 surprise_t0="zero placeholder; exclude t0", forward_process="(1-sigma)*x0+sigma*epsilon",
                 joint_forward="all 65 frames -> 9 latent frames jointly; K=4 batched at sigma>0, single forward at t0",
                 wan_template="scripts/intphys/T03/wan_adapter.py + run_row.py")
        return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--group", choices=["main"], default="main")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--clips")
    ap.add_argument("--s0", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/intphys_manifest_v1.csv")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "data/intphys_frames")
    ap.add_argument("--output-root", type=Path, default=T_OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    expected = hashlib.md5(args.manifest.read_bytes()).hexdigest()
    ready = args.manifest.with_name("INTERFACE_READY").read_text().split()[0]
    if ready != expected:
        raise RuntimeError("INTERFACE_READY manifest checksum mismatch")
    rows = select(args)
    from mass_probe.intphys.video_io import atomic_save, load_video, surprise_metadata

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_interop_threads(1)
    n_layers = 6 if args.tiny else 48
    dim = 64 if args.tiny else 4096
    t_lat = 9
    layers = [f"blocks.{i}" for i in range(n_layers)]
    proto, digest = protocol(layers, t_lat, args.tiny)
    out = args.output_root / ROW / args.group
    print(json.dumps(dict(event="START", row=ROW, shard=args.shard, clips=len(rows), protocol_hash=digest, out=str(out),
                          pid=os.getpid())), flush=True)
    pending = [r for r in rows if not complete(out / (r["clip_id"] + ".npz"), digest, n_layers, len(SIGMAS), t_lat, dim)]
    if args.check_only:
        print(json.dumps(dict(event="CHECK", total=len(rows), missing_or_invalid=len(pending), passed=not pending)), flush=True)
        return int(bool(pending))
    if not pending:
        print("COMPLETE: all selected clips validated; no model loaded", flush=True)
        return 0
    for r in pending:
        if not (args.frames_dir / (r["clip_id"] + ".npy")).exists():
            raise FileNotFoundError(args.frames_dir / (r["clip_id"] + ".npy"))
    pid_dir = Path(os.environ.get("OUTPUT_ROOT", "./outputs")) / "logs/pids"
    pid_dir.mkdir(parents=True, exist_ok=True)
    tag = f"ltx_intphys_{'debug_' if args.debug else ''}{args.shard.replace('/', 'of')}{'_tiny' if args.tiny else ''}"
    pidfile = pid_dir / (tag + ".pid")
    lock = (pid_dir / (tag + ".lock")).open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pidfile.write_text(str(os.getpid()) + "\n")
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    cuda = torch.device(args.device).type == "cuda"
    try:
        t0 = time.perf_counter()
        adapter = Adapter(args.device, args.tiny)
        if cuda:
            torch.cuda.synchronize()
        load_seconds = time.perf_counter() - t0
        assert adapter.layers == layers and adapter.dim == dim and adapter.t_lat == t_lat
        description = adapter.describe()
        print(json.dumps(dict(event="MODEL_READY", load_seconds=load_seconds)), flush=True)
        for r in pending:
            if STOP:
                break
            start = time.perf_counter()
            x, source_indices, _ = load_video(r, args.frames_dir)
            fps = clip_fps(r)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            cs = time.perf_counter()
            arrays = adapter.extract(x, fps)
            if cuda:
                torch.cuda.synchronize()
            compute_seconds = time.perf_counter() - cs
            validate(arrays, n_layers, len(SIGMAS), t_lat, dim)
            means = arrays["surprise"].mean(axis=(1, 2)).tolist()
            measurement = dict(compute_seconds=compute_seconds, seconds_before_write=time.perf_counter() - start,
                               load_seconds=load_seconds,
                               peak_allocated_GiB=(torch.cuda.max_memory_allocated() / 2**30) if cuda else 0.0,
                               peak_reserved_GiB=(torch.cuda.max_memory_reserved() / 2**30) if cuda else 0.0,
                               shapes={k: list(a.shape) for k, a in arrays.items()},
                               dtypes={k: str(a.dtype) for k, a in arrays.items()},
                               surprise_means=means, surprise_increasing=means[2] > means[1])
            meta = dict(protocol=proto, protocol_hash=digest, row=ROW, model_id=ROW, layers=layers, sigmas=SIGMAS,
                        **{"T'": t_lat}, resolution=[SIZE, SIZE], pooling_version=POOL_VERSION, dtype="float16",
                        source_indices=source_indices, cache_indices=list(range(N_IN)), clip_id=r["clip_id"],
                        dataset=r["dataset"], manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        surprise_valid_sigmas=["t255", "t671"], noise_seeds=[1000, 1001, 1002, 1003], rope_fps=fps,
                        cache_groups=adapter.LC.latent_frame_groups(N_IN),
                        model_description=description, measurement=measurement,
                        **surprise_metadata(ROW, description))
            atomic_save(out / (r["clip_id"] + ".npz"), arrays, meta)
            print(json.dumps(dict(event="CLIP", clip_id=r["clip_id"], fps=fps,
                                  total_seconds=time.perf_counter() - start, **{k: v for k, v in measurement.items()
                                                                               if k not in ("shapes", "dtypes")})),
                  flush=True)
            del arrays, x
        print("STOPPED at clip boundary" if STOP else "COMPLETE", flush=True)
        return 143 if STOP else 0
    finally:
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
