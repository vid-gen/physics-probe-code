"""Extract sparsh-vjepa-base features (official 4-frame video input) for all index.parquet rows.

Modes:
  --smoke    strict-load / shape / determinism smoke test -> outputs/setup_sparsh-vjepa-base/smoke.json
  (default)  full extraction (29,104 rows, fp32) + self-check:
               outputs/R1/features/sparsh-vjepa-base_inmain_{patch_mean,register}.npy
               outputs/setup_sparsh-vjepa-base/{clip_index.parquet, extract_meta.json,
                                                 feature_check.json}

Run (own venv; shared files are read-only):
  cd <OUTPUT_ROOT>/tactile/work && PYTHONPATH=src:third_party/sparsh \
    <OUTPUT_ROOT>/virtualenvs/touch_sparsh_vjepa/bin/python scripts/54_extract_sparsh_vjepa.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "sparsh"))

from touch_probe import encoders_sparsh_vjepa as V
from touch_probe.preprocess import read_background_rgb

INDEX = ROOT / "outputs/R1/features/index.parquet"
FEAT_DIR = ROOT / "outputs/R1/features"
SETUP = ROOT / "outputs/setup_sparsh-vjepa-base"
MIN_FREE_GB = 30.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def set_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def gpu_free_gb() -> float:
    out = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    return float(out[0]) / 1024.0


def wait_for_gpu(min_free_gb: float = MIN_FREE_GB, timeout_s: int = 3600) -> float:
    t0 = time.time()
    while True:
        free = gpu_free_gb()
        if free >= min_free_gb:
            log(f"nvidia-smi free memory {free:.1f} GB >= {min_free_gb} GB -> start")
            return free
        if time.time() - t0 > timeout_s:
            raise RuntimeError(
                f"GPU free memory {free:.1f} GB < {min_free_gb} GB for {timeout_s}s"
            )
        log(f"GPU free {free:.1f} GB < {min_free_gb} GB, waiting 30 s")
        time.sleep(30)


class ClipDataset(Dataset):
    def __init__(self, clip_index: pd.DataFrame, rows: np.ndarray | None = None):
        self.ci = clip_index
        self.rows = np.arange(len(clip_index)) if rows is None else np.asarray(rows)
        self.paths = [
            clip_index[f"clip_path_{t}"].tolist() for t in range(V.NUM_FRAMES)
        ]
        self.bg = clip_index["background_path"].tolist()
        self._bg_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, j: int):
        i = int(self.rows[j])
        bgp = self.bg[i]
        if bgp not in self._bg_cache:
            self._bg_cache[bgp] = read_background_rgb(bgp)
        x = V.make_clip(
            [self.paths[t][i] for t in range(V.NUM_FRAMES)], bg=self._bg_cache[bgp]
        )
        return x, i


def run_forward(enc, x: torch.Tensor, bs_gpu: int, device: str):
    """Forward x in chunks of bs_gpu; on CUDA OOM halve bs_gpu and retry. Returns (dict, bs_gpu)."""
    while True:
        try:
            outs = {p: [] for p in V.POOLS}
            for s in range(0, x.shape[0], bs_gpu):
                o = enc(x[s : s + bs_gpu].to(device, non_blocking=True))
                for p in V.POOLS:
                    outs[p].append(o[p].float().cpu())
            return {p: torch.cat(v).numpy() for p, v in outs.items()}, bs_gpu
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs_gpu == 1:
                raise
            bs_gpu = max(1, bs_gpu // 2)
            log(f"CUDA OOM -> batch halved to {bs_gpu}")


def smoke(device: str) -> dict:
    set_fp32()
    torch.manual_seed(0)
    enc = V.load_encoder(device)
    from safetensors.torch import load_file

    sd = load_file(str(V.WEIGHTS))
    msd = enc.backbone.state_dict()
    max_param_diff = max(float((msd[k].cpu() - sd[k]).abs().max()) for k in sd)
    x = torch.rand(2, V.IN_CHANS, V.NUM_FRAMES, *V.IMG_SIZE, device=device)
    t1 = enc.forward_tokens(x)
    t2 = enc.forward_tokens(x)
    o1, o2 = enc(x), enc(x)
    rep = max(float((o1[p] - o2[p]).abs().max()) for p in V.POOLS)
    rep_tok = float((t1["x_norm_patchtokens"] - t2["x_norm_patchtokens"]).abs().max())
    ix = pd.read_parquet(INDEX)
    ci = V.build_clip_index(ix.iloc[:16])
    xr = torch.stack([ClipDataset(ci)[j][0] for j in (0, 15)])
    orr = enc(xr.to(device))
    pe = enc.backbone.pos_embed(torch.device(device))
    res = {
        "encoder": V.ENC_NAME,
        "weights": str(V.WEIGHTS),
        "weights_sha256": sha256_file(V.WEIGHTS),
        "weights_sha256_expected": V.WEIGHTS_SHA256,
        "n_ckpt_tensors": enc.n_ckpt_tensors,
        "n_params": int(sum(p.numel() for p in enc.backbone.parameters())),
        "strict_true_load_ok": True,
        "missing_keys": enc.missing_keys,
        "unexpected_keys": enc.unexpected_keys,
        "max_abs_param_vs_ckpt": max_param_diff,
        "patch_embed_proj_weight_shape": list(sd["patch_embed.proj.weight"].shape),
        "pos_embed_frequency_bands_shape": list(sd["pos_embed.frequency_bands"].shape),
        "register_tokens_shape": list(sd["register_tokens"].shape),
        "register_tokens_std": float(sd["register_tokens"].std()),
        "sinusoidal_pos_grid": [
            int(v) for v in enc.backbone.pos_embed.patches_resolution
        ],
        "pos_embed_shape": list(pe.shape),
        "input_shape": list(x.shape),
        "x_norm_patchtokens_shape": list(t1["x_norm_patchtokens"].shape),
        "x_norm_regtokens_shape": list(t1["x_norm_regtokens"].shape),
        "pooled_shapes": {p: list(o1[p].shape) for p in V.POOLS},
        "repeat_forward_maxdiff_pooled": rep,
        "repeat_forward_maxdiff_tokens": rep_tok,
        "real_clip_rows": ci.loc[
            [0, 15],
            [
                "frame_id",
                "clip_idx_0",
                "clip_idx_1",
                "clip_idx_2",
                "clip_idx_3",
                "n_pad_frames",
            ],
        ].to_dict("records"),
        "real_clip_input_range": [float(xr.min()), float(xr.max())],
        "real_clip_outputs_finite": bool(
            all(torch.isfinite(orr[p]).all() for p in V.POOLS)
        ),
        "precision": "fp32 (allow_tf32=False)",
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "torch": torch.__version__,
    }
    ok = (
        not res["missing_keys"]
        and not res["unexpected_keys"]
        and rep == 0.0
        and rep_tok == 0.0
        and res["x_norm_patchtokens_shape"] == [2, V.N_TOKENS, V.DIM]
    )
    res["smoke_pass"] = bool(ok)
    return res


def extract(args) -> None:
    set_fp32()
    device = args.device
    ix = pd.read_parquet(INDEX)
    n = len(ix)
    log(f"index rows {n}")
    ci = V.build_clip_index(ix)
    same_km2 = bool(
        (ci["clip_path_1"].to_numpy() == ix["km2_frame_path"].to_numpy()).all()
    )
    if not same_km2:
        raise RuntimeError("clip offset-1 frame != index km2_frame_path")
    SETUP.mkdir(parents=True, exist_ok=True)
    ci.to_parquet(SETUP / "clip_index.parquet", index=False)
    pad_rows = int((ci["n_pad_frames"] > 0).sum())
    pad_slots = int(ci["n_pad_frames"].sum())
    pad_by_k = ci.groupby("frame_idx")["n_pad_frames"].sum().to_dict()
    log(
        f"padded rows {pad_rows} / {n}; padded frame slots {pad_slots} / {n * V.NUM_FRAMES}"
    )

    free0 = wait_for_gpu()
    enc = V.load_encoder(device)
    assert not enc.missing_keys and not enc.unexpected_keys
    ds = ClipDataset(ci)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    feats = {p: np.full((n, V.DIM), np.nan, dtype=np.float32) for p in V.POOLS}
    seen = np.zeros(n, dtype=bool)
    bs_gpu = args.batch_size
    t0 = time.time()
    gpu_t = 0.0
    for b, (x, idx) in enumerate(dl):
        idx = idx.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out, bs_gpu = run_forward(enc, x, bs_gpu, device)
        torch.cuda.synchronize()
        gpu_t += time.time() - ts
        for p in V.POOLS:
            feats[p][idx] = out[p]
        seen[idx] = True
        if b % 100 == 0 or b == len(dl) - 1:
            log(
                f"batch {b + 1}/{len(dl)} elapsed {time.time() - t0:.1f}s (gpu bs {bs_gpu})"
            )
    wall = time.time() - t0
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    files = {}
    for p in V.POOLS:
        if not np.isfinite(feats[p]).all():
            raise RuntimeError(f"non-finite features in {p}")
        f = FEAT_DIR / f"{V.ENC_NAME}_inmain_{p}.npy"
        np.save(f, feats[p])
        files[p] = {
            "path": str(f),
            "shape": list(feats[p].shape),
            "dtype": str(feats[p].dtype),
            "sha256": sha256_file(f),
        }
        log(f"saved {f} {feats[p].shape}")
    meta = {
        "encoder": V.ENC_NAME,
        "weights_sha256": sha256_file(V.WEIGHTS),
        "n_rows": n,
        "index_sha256": sha256_file(INDEX),
        "input": {
            "format": "video [B, 3, 4, 320, 240]",
            "frame_stride": V.FRAME_STRIDE,
            "tensor_time_order": "[k, k-2, k-4, k-6] (clipped at 0; current frame first)",
            "per_frame": "diff_image (bg subtraction, rotate, 4:3 crop) -> Resize(320,240) "
            "antialias -> ToTensor",
        },
        "padding": {
            "rows_with_padding": pad_rows,
            "padded_frame_slots": pad_slots,
            "padded_slots_by_frame_idx": {int(k): int(v) for k, v in pad_by_k.items()},
            "total_frame_slots": n * V.NUM_FRAMES,
        },
        "clip_offset1_equals_km2_frame_path": same_km2,
        "batch_size": args.batch_size,
        "final_gpu_batch": bs_gpu,
        "num_workers": args.num_workers,
        "gpu_free_gb_at_start": free0,
        "wall_seconds": wall,
        "gpu_forward_seconds": gpu_t,
        "files": files,
        "strict_load": {"missing": enc.missing_keys, "unexpected": enc.unexpected_keys},
        "precision": "fp32 (allow_tf32=False for matmul and cudnn)",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }
    (SETUP / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    check(enc, ci, ix, feats, device)


def check(enc, ci: pd.DataFrame, ix: pd.DataFrame, feats: dict, device: str) -> None:
    """bs=1 recompute of 64 random rows (paths rebuilt from index.parquet independently), NaN,
    200-row frame_id alignment."""
    rng = np.random.default_rng(0)
    n = len(ix)
    rows64 = np.sort(rng.choice(n, 64, replace=False))
    key = {
        (s, int(k)): fp
        for s, k, fp in zip(ix["sequence_id"], ix["frame_idx"], ix["frame_path"])
    }
    diffs = {p: [] for p in V.POOLS}
    bgc: dict[str, np.ndarray] = {}
    for i in rows64:
        r = ix.iloc[i]
        k = int(r["frame_idx"])
        paths = [key[(r["sequence_id"], max(k - o, 0))] for o in (0, 2, 4, 6)]
        if r["background_path"] not in bgc:
            bgc[r["background_path"]] = read_background_rgb(r["background_path"])
        x = V.make_clip(paths, bg=bgc[r["background_path"]])[None].to(device)
        o = enc(x)
        for p in V.POOLS:
            diffs[p].append(
                float(np.abs(o[p].float().cpu().numpy()[0] - feats[p][i]).max())
            )
    rows200 = np.sort(rng.choice(n, 200, replace=False))
    align = bool(
        (ci["frame_id"].to_numpy()[rows200] == ix["frame_id"].to_numpy()[rows200]).all()
        and (
            ci["feat_row"].to_numpy()[rows200] == ix["feat_row"].to_numpy()[rows200]
        ).all()
        and (ci["feat_row"].to_numpy() == np.arange(n)).all()
    )
    res = {
        "bs1_recompute_rows": rows64.tolist(),
        "bs1_recompute_maxdiff": {p: max(v) for p, v in diffs.items()},
        "bs1_tol": 1e-4,
        "nan_count": {p: int(np.isnan(f).sum()) for p, f in feats.items()},
        "all_finite": {p: bool(np.isfinite(f).all()) for p, f in feats.items()},
        "frame_id_alignment_rows": rows200.tolist(),
        "frame_id_alignment_ok": align,
        "n_rows": {p: int(f.shape[0]) for p, f in feats.items()},
        "dim": {p: int(f.shape[1]) for p, f in feats.items()},
        "feature_stats": {
            p: {
                "mean": float(f.mean()),
                "std": float(f.std()),
                "min_row_norm": float(np.linalg.norm(f, axis=1).min()),
            }
            for p, f in feats.items()
        },
    }
    res["pass"] = bool(
        all(v <= 1e-4 for v in res["bs1_recompute_maxdiff"].values())
        and all(v == 0 for v in res["nan_count"].values())
        and align
    )
    (SETUP / "feature_check.json").write_text(json.dumps(res, indent=2))
    log(
        f"check: bs1 maxdiff {res['bs1_recompute_maxdiff']} nan {res['nan_count']} "
        f"align {align} -> pass {res['pass']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.batch_size > 32:
        raise ValueError("batch size must be <= 32 for the 4-frame input")
    if args.num_workers is None:
        args.num_workers = 4 if os.getloadavg()[0] > 100 else 8
    SETUP.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        res = smoke(args.device)
        (SETUP / "smoke.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        if not res["smoke_pass"]:
            sys.exit(1)
    else:
        extract(args)


if __name__ == "__main__":
    main()
