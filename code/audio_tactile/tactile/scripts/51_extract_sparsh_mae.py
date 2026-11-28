"""sparsh-mae-base: weights download, smoke test, feature extraction, feature self-check.

Stages (run in the dedicated venv <OUTPUT_ROOT>/virtualenvs/touch_sparsh_mae):
  download : HF facebook/sparsh-mae-base *.safetensors + README.md -> weights/sparsh-mae-base/,
             download manifest -> weights/sparsh-mae-base/manifest.json
  smoke    : inferred config, strict load, output dims, repeat-forward determinism
             -> outputs/setup_sparsh-mae-base/smoke.json
  extract  : IN-main features for all rows of outputs/R1/features/index.parquet (read-only),
             fp32, batch 64 (halved on OOM) -> outputs/R1/features/sparsh-mae-base_inmain_<pool>.npy
             (+ outputs/setup_sparsh-mae-base/{extract_meta.json, extract_rows.parquet})
  check    : shapes / NaN, bs=1 and bs=64 recompute of 64 random rows, frame_id alignment of 200
             random rows -> outputs/setup_sparsh-mae-base/feature_check.json

Run:
  cd <OUTPUT_ROOT>/tactile/work && HF_HOME=<OUTPUT_ROOT>/cache/hf \
  PYTHONPATH=src:third_party/sparsh <OUTPUT_ROOT>/virtualenvs/touch_sparsh_mae/bin/python \
    scripts/51_extract_sparsh_mae.py --stage {download,smoke,extract,check}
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

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "sparsh"))

from touch_probe.encoders_sparsh_mae import (
    ENC_NAME,
    WEIGHTS,
    SparshMAEEncoder,
    infer_config,
    read_shapes,
)
from touch_probe.features import (
    InMainDataset,
    build_index,
    resolve,
    set_fp32,
)
from touch_probe.preprocess import make_input

HF_REPO = "facebook/sparsh-mae-base"
WDIR = ROOT / "weights" / ENC_NAME
SETUP = ROOT / "outputs" / f"setup_{ENC_NAME}"
FEAT = ROOT / "outputs/R1/features"
INDEX = FEAT / "index.parquet"
MANIFEST = ROOT / "outputs/R1/manifest.parquet"
MIN_FREE_MIB = 30 * 1024
MAX_BS = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_path(pool: str) -> Path:
    return FEAT / f"{ENC_NAME}_inmain_{pool}.npy"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_download() -> None:
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.time()
    api = HfApi()
    info = api.model_info(HF_REPO, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings}
    WDIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        HF_REPO,
        revision=info.sha,
        local_dir=str(WDIR),
        allow_patterns=["*.safetensors", "README.md"],
    )
    files = []
    for p in sorted(WDIR.iterdir()):
        if not p.is_file():
            continue
        s = siblings.get(p.name)
        lfs = getattr(s, "lfs", None) if s is not None else None
        lfs_sha = None
        if lfs is not None:
            lfs_sha = lfs.sha256 if hasattr(lfs, "sha256") else lfs.get("sha256")
        sha = sha256_file(p)
        files.append(
            {
                "model": ENC_NAME,
                "hf_repo": HF_REPO,
                "hf_revision": info.sha,
                "file": str(p.relative_to(ROOT)),
                "size_bytes": p.stat().st_size,
                "hf_size_bytes": getattr(s, "size", None) if s is not None else None,
                "sha256": sha,
                "hf_lfs_sha256": lfs_sha,
            }
        )
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_url": f"https://huggingface.co/{HF_REPO}",
        "note": "Only *.safetensors (backbone) + README.md downloaded; *.ckpt NOT downloaded.",
        "hf_repo_files": sorted(siblings),
        "files": files,
        "seconds": time.time() - t0,
    }
    (WDIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def stage_smoke() -> None:
    set_fp32()
    t0 = time.time()
    shapes = read_shapes(WEIGHTS)
    cfg = infer_config(shapes)
    enc = SparshMAEEncoder().cuda().eval()
    from safetensors.torch import load_file

    sd = load_file(str(WEIGHTS))
    msd = enc.backbone.state_dict()
    max_param_diff = max(
        float((msd[k].float().cpu() - v.float()).abs().max()) if v.numel() else 0.0
        for k, v in sd.items()
    )
    g = torch.Generator().manual_seed(0)
    x_rand = torch.rand(2, cfg.in_chans, 224, 224, generator=g).cuda()
    idx = pd.read_parquet(INDEX)
    x_real = torch.stack(
        [
            make_input(
                resolve(idx.at[r, "frame_path"]),
                resolve(idx.at[r, "km2_frame_path"]),
                resolve(idx.at[r, "background_path"]),
            )
            for r in (0, 1000)
        ]
    ).cuda()
    res_fwd = {}
    for tag, x in (("random", x_rand), ("real_rows_0_1000", x_real)):
        raw1 = enc.backbone.forward_features(x)
        raw2 = enc.backbone.forward_features(x)
        o1, o2 = enc(x), enc(x)
        res_fwd[tag] = {
            "input_shape": list(x.shape),
            "x_norm_patchtokens_shape": list(raw1["x_norm_patchtokens"].shape),
            "x_norm_regtokens_shape": list(raw1["x_norm_regtokens"].shape),
            "pool_shapes": {p: list(v.shape) for p, v in o1.items()},
            "repeat_forward_maxdiff_tokens": float(
                (raw1["x_norm_patchtokens"] - raw2["x_norm_patchtokens"]).abs().max()
            ),
            "repeat_forward_maxdiff_pools": {
                p: float((o1[p] - o2[p]).abs().max()) for p in o1
            },
            "all_finite": bool(all(torch.isfinite(v).all() for v in o1.values())),
            "patch_mean_norms": o1["patch_mean"].norm(dim=1).tolist(),
        }
    out = {
        "encoder": ENC_NAME,
        "weights": str(WEIGHTS),
        "weights_sha256": sha256_file(WEIGHTS),
        "inferred_config": {**cfg.__dict__, "pools": list(cfg.pools)},
        "constructor": (
            f"tactile_ssl.model.{cfg.arch}(img_size=224, patch_size={cfg.patch_size}, "
            f"in_chans={cfg.in_chans}, pos_embed_fn='{cfg.pos_embed_fn}', "
            f"num_register_tokens={cfg.num_register_tokens}, "
            f"init_values={1 if cfg.layerscale else 0})"
        ),
        "n_ckpt_tensors": enc.n_ckpt_tensors,
        "n_model_state_tensors": len(msd),
        "n_params": int(sum(p.numel() for p in enc.backbone.parameters())),
        "strict_true_load_ok": True,
        "missing_keys": enc.missing_keys,
        "unexpected_keys": enc.unexpected_keys,
        "max_abs_diff_model_state_vs_ckpt": max_param_diff,
        "forward": res_fwd,
        "dim": enc.dim,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "precision": "fp32 (allow_tf32=False)",
        "seconds": time.time() - t0,
    }
    SETUP.mkdir(parents=True, exist_ok=True)
    (SETUP / "smoke.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def gpu_free_mib() -> int:
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(q.stdout.strip().splitlines()[0])


def wait_for_gpu(min_free_mib: int = MIN_FREE_MIB, timeout_s: int = 1800) -> int:
    t0 = time.time()
    while True:
        free = gpu_free_mib()
        if free >= min_free_mib:
            return free
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"GPU free memory {free} MiB < {min_free_mib} MiB after wait")
        log(f"GPU free {free} MiB < {min_free_mib} MiB, waiting 30 s")
        time.sleep(30)


def forward_oom_safe(enc, x: torch.Tensor, state: dict) -> dict[str, torch.Tensor]:
    """Forward in chunks of state['chunk']; on CUDA OOM halve the chunk and retry."""
    while True:
        try:
            outs = [enc(x[i : i + state["chunk"]]) for i in range(0, len(x), state["chunk"])]
            return {p: torch.cat([o[p] for o in outs]) for p in outs[0]}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if state["chunk"] == 1:
                raise
            state["chunk"] //= 2
            state["n_oom"] += 1
            log(f"OOM -> chunk {state['chunk']}")


def stage_extract(batch_size: int) -> None:
    from torch.utils.data import DataLoader

    assert batch_size <= MAX_BS
    set_fp32()
    t0 = time.time()
    free0 = wait_for_gpu()
    load1 = os.getloadavg()[0]
    num_workers = 8 if load1 <= 100 else 4
    log(f"GPU free {free0} MiB; load {load1:.1f}; num_workers {num_workers}")
    index_sha_before = sha256_file(INDEX)
    index = pd.read_parquet(INDEX)
    n = len(index)
    enc = SparshMAEEncoder().cuda().eval()
    pools = enc.pools
    feats = {p: np.full((n, enc.dim), np.nan, dtype=np.float32) for p in pools}
    ds = InMainDataset(index)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    pin_memory=True)
    seen = np.zeros(n, dtype=bool)
    state = {"chunk": batch_size, "n_oom": 0}
    gpu_s = 0.0
    for b, (x, idx) in enumerate(dl):
        x = x.cuda(non_blocking=True).float()
        idx = idx.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out = forward_oom_safe(enc, x, state)
        torch.cuda.synchronize()
        gpu_s += time.time() - ts
        for p in pools:
            feats[p][idx] = out[p].float().cpu().numpy()
        seen[idx] = True
        if b % 50 == 0 or b == len(dl) - 1:
            log(f"batch {b + 1}/{len(dl)}  elapsed {time.time() - t0:.1f}s")
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    files = {}
    for p, arr in feats.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in {p}")
        np.save(npy_path(p), arr)
        files[p] = {"path": str(npy_path(p)), "shape": list(arr.shape), "dtype": str(arr.dtype),
                    "sha256": sha256_file(npy_path(p))}
    SETUP.mkdir(parents=True, exist_ok=True)
    index[["feat_row", "frame_id", "frame_path", "km2_frame_path"]].to_parquet(
        SETUP / "extract_rows.parquet", index=False
    )
    meta = {
        "encoder": ENC_NAME,
        "n_frames": n,
        "pools": list(pools),
        "batch_size": batch_size,
        "final_chunk": state["chunk"],
        "n_oom": state["n_oom"],
        "num_workers": num_workers,
        "gpu_free_mib_at_start": free0,
        "loadavg_at_start": load1,
        "gpu_forward_seconds": gpu_s,
        "wall_seconds": time.time() - t0,
        "files": files,
        "index_sha256_before": index_sha_before,
        "index_sha256_after": sha256_file(INDEX),
        "strict_load": {"missing": enc.missing_keys, "unexpected": enc.unexpected_keys},
        "inferred_config": enc.cfg.__dict__,
        "input": "IN-main [diff(k), diff(k-2)] 6x224x224 (touch_probe.features.InMainDataset)",
        "precision": "fp32 (allow_tf32=False)",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
    }
    (SETUP / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def _inputs(index: pd.DataFrame, rows) -> torch.Tensor:
    return torch.stack(
        [
            make_input(
                resolve(index.at[r, "frame_path"]),
                resolve(index.at[r, "km2_frame_path"]),
                resolve(index.at[r, "background_path"]),
            )
            for r in rows
        ]
    )


def stage_check() -> None:
    set_fp32()
    t0 = time.time()
    index = pd.read_parquet(INDEX)
    n = len(index)
    res: dict = {"encoder": ENC_NAME, "n_index": n, "index_sha256": sha256_file(INDEX)}
    rebuilt = build_index(pd.read_parquet(MANIFEST))
    res["index_equals_build_index_manifest"] = bool(
        len(rebuilt) == n
        and (rebuilt["frame_id"].to_numpy() == index["frame_id"].to_numpy()).all()
        and (rebuilt["km2_frame_path"].to_numpy() == index["km2_frame_path"].to_numpy()).all()
    )
    enc = SparshMAEEncoder().cuda().eval()
    arrs = {p: np.load(npy_path(p)) for p in enc.pools}
    res["arrays"] = {
        p: {
            "path": str(npy_path(p)),
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "n_nan": int(np.isnan(a).sum()),
            "n_inf": int(np.isinf(a).sum()),
            "n_unique_rows_first1000": len(np.unique(a[:1000], axis=0)),
            "mean_row_norm": float(np.linalg.norm(a, axis=1).mean()),
        }
        for p, a in arrs.items()
    }
    rows64 = np.sort(np.random.default_rng(0).choice(n, size=64, replace=False))
    x64 = _inputs(index, rows64).cuda()
    out64 = enc(x64)
    d_bs1, d_bs64, d_bs1_vs_bs64 = {}, {}, {}
    for p, a in arrs.items():
        o1 = np.concatenate([enc(x64[j : j + 1])[p].cpu().numpy() for j in range(len(rows64))])
        o64 = out64[p].cpu().numpy()
        d_bs1[p] = float(np.abs(o1 - a[rows64]).max())
        d_bs64[p] = float(np.abs(o64 - a[rows64]).max())
        d_bs1_vs_bs64[p] = float(np.abs(o1 - o64).max())
    res["recompute64_rows"] = rows64.tolist()
    res["recompute64_bs1_vs_cache_maxabsdiff"] = d_bs1
    res["recompute64_bs64_vs_cache_maxabsdiff"] = d_bs64
    res["recompute64_bs1_vs_bs64_maxabsdiff"] = d_bs1_vs_bs64
    rows200 = np.sort(np.random.default_rng(1).choice(n, size=200, replace=False))
    rec = pd.read_parquet(SETUP / "extract_rows.parquet")
    res["align200_frame_id_equal"] = bool(
        (rec["frame_id"].to_numpy()[rows200] == index["frame_id"].to_numpy()[rows200]).all()
        and (rec["feat_row"].to_numpy()[rows200] == rows200).all()
    )
    res["extract_rows_equal_index_all"] = bool(
        len(rec) == n and (rec["frame_id"].to_numpy() == index["frame_id"].to_numpy()).all()
    )
    rec200 = []
    for i in range(0, 200, 64):
        rec200.append(enc(_inputs(index, rows200[i : i + 64]).cuda())["patch_mean"].cpu().numpy())
    rec200 = np.concatenate(rec200)
    a = arrs["patch_mean"]
    res["align200_recompute_maxabsdiff_patch_mean"] = float(np.abs(rec200 - a[rows200]).max())
    at = torch.from_numpy(a).cuda()
    d = torch.cdist(torch.from_numpy(rec200).cuda(), at)
    nn_idx = d.argmin(dim=1).cpu().numpy()
    res["align200_nearest_row_is_self"] = int((nn_idx == rows200).sum())
    res["align200_rows"] = rows200.tolist()
    res["seconds"] = time.time() - t0
    (SETUP / "feature_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_rows")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["download", "smoke", "extract", "check"])
    ap.add_argument("--batch-size", type=int, default=MAX_BS)
    args = ap.parse_args()
    {
        "download": stage_download,
        "smoke": stage_smoke,
        "extract": lambda: stage_extract(args.batch_size),
        "check": stage_check,
    }[args.stage]()


if __name__ == "__main__":
    main()
