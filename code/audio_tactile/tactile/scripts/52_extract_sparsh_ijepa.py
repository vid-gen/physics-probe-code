"""sparsh-ijepa-base: weights download, smoke test, IN-main feature extraction, self-check.

Stages (``--stage``):
  download : HF facebook/sparsh-ijepa-base (*.safetensors + README.md) -> weights/sparsh-ijepa-base/,
             download manifest -> weights/sparsh-ijepa-base/manifest.json
  smoke    : infer config from safetensors keys, strict load, dims, 2x forward determinism
             -> outputs/setup_sparsh-ijepa-base/smoke.json
  extract  : all 29,104 rows of outputs/R1/features/index.parquet (read-only), fp32, batch 64
             (OOM -> halve and retry) -> outputs/R1/features/sparsh-ijepa-base_inmain_<pool>.npy
  check    : bs=1 recompute of 64 random rows (rng 0), NaN check, 200 random rows (rng 1)
             frame_id alignment + content recompute -> outputs/setup_sparsh-ijepa-base/feature_check.json
  regdiag  : diagnostic of the (untrained) register token, 256 rows -> .../register_diag.json

Run (each stage):
  cd <OUTPUT_ROOT>/tactile/work && HF_HOME=<OUTPUT_ROOT>/cache/hf \
  PYTHONPATH=src:third_party/sparsh <OUTPUT_ROOT>/virtualenvs/touch_sparsh_ijepa/bin/python \
    scripts/52_extract_sparsh_ijepa.py --stage <download|smoke|extract|check|regdiag>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "sparsh"))

ENC = "sparsh-ijepa-base"
HF_REPO = "facebook/sparsh-ijepa-base"
WDIR = ROOT / "weights" / ENC
SETUP = ROOT / "outputs" / f"setup_{ENC}"
FEAT = ROOT / "outputs/R1/features"
INDEX = FEAT / "index.parquet"
MIN_FREE_MIB = 30 * 1024
MAX_BS = 64


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_path(pool: str) -> Path:
    return FEAT / f"{ENC}_inmain_{pool}.npy"


def stage_download() -> None:
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.time()
    api = HfApi()
    info = api.model_info(HF_REPO, files_metadata=True)
    rev = info.sha
    siblings = {s.rfilename: s for s in info.siblings}
    local = snapshot_download(
        HF_REPO,
        revision=rev,
        allow_patterns=["*.safetensors", "README.md"],
        local_dir=str(WDIR),
    )
    files = []
    for name in sorted(siblings):
        s = siblings[name]
        p = WDIR / name
        if not p.exists():
            continue
        lfs = s.lfs.sha256 if s.lfs is not None else None
        d = sha256(p)
        files.append(
            {
                "model": ENC,
                "hf_repo": HF_REPO,
                "hf_revision": rev,
                "file": str(p.relative_to(ROOT)),
                "size_bytes": p.stat().st_size,
                "hf_size_bytes": s.size,
                "sha256": d,
                "hf_lfs_sha256": lfs,
            }
        )
    man = {
        "created": dt.datetime.now(dt.timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds"),
        "source_url": f"https://huggingface.co/{HF_REPO}",
        "repo_files": sorted(siblings),
        "note": "Only *.safetensors (backbone) + README.md downloaded; *.ckpt not downloaded.",
        "local_dir": str(local),
        "download_seconds": time.time() - t0,
        "files": files,
    }
    (WDIR / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))
    st = [f for f in files if f["file"].endswith(".safetensors")]


def stage_smoke() -> None:
    import torch
    from safetensors.torch import load_file

    from touch_probe.encoders_sparsh_ijepa import WEIGHTS, SparshIJEPAEncoder
    from touch_probe.features import set_fp32

    set_fp32()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(str(WEIGHTS))
    enc = SparshIJEPAEncoder().to(dev).eval()
    msd = enc.backbone.state_dict()
    max_param_diff = max(float((msd[k].cpu() - v).abs().max()) for k, v in sd.items())
    torch.manual_seed(0)
    x = torch.rand(2, enc.cfg.in_chans, 224, 224, device=dev)
    full = enc.backbone.forward_features(x)
    o1, o2 = enc(x), enc(x)
    res = {
        "encoder": ENC,
        "weights": str(WEIGHTS),
        "weights_sha256": sha256(WEIGHTS),
        "inferred_config": enc.cfg.to_dict(),
        "build_kwargs": enc.build_kwargs,
        "n_params": int(sum(p.numel() for p in enc.backbone.parameters())),
        "n_ckpt_tensors": enc.n_ckpt_tensors,
        "ckpt_keys_sample": sorted(sd)[:12],
        "ckpt_nonblock_keys": sorted(k for k in sd if not k.startswith("blocks.")),
        "missing_keys": enc.missing_keys,
        "unexpected_keys": enc.unexpected_keys,
        "strict_true_load_ok": True,
        "loaded_vs_ckpt_max_abs_diff": max_param_diff,
        "input_shape": list(x.shape),
        "x_norm_patchtokens_shape": list(full["x_norm_patchtokens"].shape),
        "x_norm_regtokens_shape": list(full["x_norm_regtokens"].shape),
        "pools": list(enc.pools),
        "pool_shapes": {p: list(o1[p].shape) for p in enc.pools},
        "repeat_forward_maxdiff": {
            p: float((o1[p] - o2[p]).abs().max()) for p in enc.pools
        },
        "finite": {p: bool(torch.isfinite(o1[p]).all()) for p in enc.pools},
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "torch": torch.__version__,
        "seconds": time.time() - t0,
    }
    SETUP.mkdir(parents=True, exist_ok=True)
    (SETUP / "smoke.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def gpu_free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.strip().splitlines()[0])


def forward_chunked(enc, x, state: dict) -> dict:
    """Forward x in chunks of state['bs']; on CUDA OOM halve bs and retry (never below 1)."""
    import torch

    while True:
        try:
            outs = [enc(x[i : i + state["bs"]]) for i in range(0, len(x), state["bs"])]
            return {p: torch.cat([o[p] for o in outs]) for p in outs[0]}
        except torch.cuda.OutOfMemoryError:
            if state["bs"] == 1:
                raise
            torch.cuda.empty_cache()
            state["bs"] = max(1, state["bs"] // 2)
            state["oom_events"] += 1
            print(f"OOM -> batch size halved to {state['bs']}", flush=True)


def stage_extract(num_workers: int) -> None:
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from touch_probe.encoders_sparsh_ijepa import load_encoder
    from touch_probe.features import InMainDataset, set_fp32

    t0 = time.time()
    free = gpu_free_mib()
    print(f"nvidia-smi free memory {free} MiB (need >= {MIN_FREE_MIB})", flush=True)
    if free < MIN_FREE_MIB:
        raise SystemExit(
            f"free GPU memory {free} MiB < {MIN_FREE_MIB} MiB; not starting"
        )
    torch.set_num_threads(4)
    set_fp32()
    index = pd.read_parquet(INDEX)
    n = len(index)
    if not (index["feat_row"].to_numpy() == np.arange(n)).all():
        raise SystemExit("index.parquet feat_row is not arange")
    enc = load_encoder("cuda")
    pools = enc.pools
    feats = {p: np.full((n, enc.dim), np.nan, dtype=np.float32) for p in pools}
    order = np.full(n, -1, dtype=np.int64)
    dl = DataLoader(
        InMainDataset(index),
        batch_size=MAX_BS,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    state = {"bs": MAX_BS, "oom_events": 0}
    gpu_s, pos = 0.0, 0
    for b, (x, idx) in enumerate(dl):
        x = x.cuda(non_blocking=True).float()
        idx = idx.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out = forward_chunked(enc, x, state)
        torch.cuda.synchronize()
        gpu_s += time.time() - ts
        for p in pools:
            feats[p][idx] = out[p].cpu().numpy()
        order[pos : pos + len(idx)] = idx
        pos += len(idx)
        if b % 50 == 0 or b == len(dl) - 1:
            print(
                f"batch {b + 1}/{len(dl)} bs={state['bs']} elapsed {time.time() - t0:.1f}s",
                flush=True,
            )
    if (order != np.arange(n)).any():
        raise SystemExit("dataloader order != index row order")
    files = {}
    for p, arr in feats.items():
        if not np.isfinite(arr).all():
            raise SystemExit(f"non-finite features in pool {p}")
        np.save(npy_path(p), arr)
        files[p] = {
            "path": str(npy_path(p)),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": sha256(npy_path(p)),
        }
    pd.DataFrame(
        {"feat_row": order, "frame_id": index["frame_id"].to_numpy()[order]}
    ).to_parquet(SETUP / "extract_row_frame_ids.parquet", index=False)
    meta = {
        "encoder": ENC,
        "n_frames": n,
        "index_parquet": str(INDEX),
        "index_sha256": sha256(INDEX),
        "pools": list(pools),
        "files": files,
        "batch_size_start": MAX_BS,
        "batch_size_final": state["bs"],
        "oom_events": state["oom_events"],
        "num_workers": num_workers,
        "gpu_free_mib_at_start": free,
        "gpu_forward_seconds": gpu_s,
        "wall_seconds": time.time() - t0,
        "precision": "fp32 (allow_tf32=False for matmul and cudnn)",
        "input": "IN-main: touch_probe.preprocess.make_input [diff(k), diff(k-2)] 6x224x224",
        "strict_load": {"missing": enc.missing_keys, "unexpected": enc.unexpected_keys},
        "inferred_config": enc.cfg.to_dict(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
    }
    (SETUP / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


def stage_check() -> None:
    import pandas as pd
    import torch

    from touch_probe.encoders_sparsh_ijepa import load_encoder
    from touch_probe.features import resolve, set_fp32
    from touch_probe.preprocess import make_input

    t0 = time.time()
    set_fp32()
    index = pd.read_parquet(INDEX)
    man = pd.read_parquet(ROOT / "outputs/R1/manifest.parquet").reset_index(drop=True)
    n = len(index)
    enc = load_encoder("cuda")
    arrs = {p: np.load(npy_path(p), mmap_mode="r") for p in enc.pools}
    res: dict = {"encoder": ENC, "n_index": n, "index_sha256": sha256(INDEX)}
    res["arrays"] = {
        p: {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "n_nan": int(np.isnan(a).sum()),
            "n_nonfinite": int((~np.isfinite(a)).sum()),
            "mean_row_norm": float(np.linalg.norm(a, axis=1).mean()),
            "n_unique_rows_first1000": len(np.unique(np.asarray(a[:1000]), axis=0)),
            "sha256": sha256(npy_path(p)),
        }
        for p, a in arrs.items()
    }

    def recompute(rows: np.ndarray) -> dict:
        d = {p: 0.0 for p in enc.pools}
        for r in rows:
            x = make_input(
                resolve(index.at[r, "frame_path"]),
                resolve(index.at[r, "km2_frame_path"]),
                resolve(index.at[r, "background_path"]),
            )[None].cuda()
            out = enc(x)
            for p in enc.pools:
                d[p] = max(
                    d[p], float(np.abs(out[p].cpu().numpy()[0] - arrs[p][r]).max())
                )
        return d

    rows64 = np.sort(np.random.default_rng(0).choice(n, size=64, replace=False))
    res["bs1_recompute_rows"] = rows64.tolist()
    res["bs1_recompute_maxabsdiff"] = recompute(rows64)

    rows200 = np.sort(np.random.default_rng(1).choice(n, size=200, replace=False))
    side = pd.read_parquet(SETUP / "extract_row_frame_ids.parquet")
    res["align200_rows_first10"] = rows200[:10].tolist()
    res["align200_sidecar_frame_id_equal"] = bool(
        (
            side["frame_id"].to_numpy()[rows200]
            == index["frame_id"].to_numpy()[rows200]
        ).all()
        and (side["feat_row"].to_numpy()[rows200] == rows200).all()
    )
    mrow = index["manifest_row"].to_numpy()[rows200]
    res["align200_manifest_frame_id_equal"] = bool(
        (
            man["frame_id"].to_numpy()[mrow] == index["frame_id"].to_numpy()[rows200]
        ).all()
    )
    res["align200_frame_id_in_path"] = bool(
        all(
            str(index.at[r, "frame_path"]).endswith(
                str(index.at[r, "frame_id"]).split("/")[-1]
            )
            for r in rows200
        )
    )
    res["align200_content_recompute_maxabsdiff"] = recompute(rows200)
    tol = 1e-4
    res["pass"] = {
        "bs1_le_1e-4": all(v <= tol for v in res["bs1_recompute_maxabsdiff"].values()),
        "no_nan": all(a["n_nonfinite"] == 0 for a in res["arrays"].values()),
        "rows_29104": all(a["shape"][0] == n == 29104 for a in res["arrays"].values()),
        "align200": res["align200_sidecar_frame_id_equal"]
        and res["align200_manifest_frame_id_equal"]
        and all(
            v <= tol for v in res["align200_content_recompute_maxabsdiff"].values()
        ),
    }
    res["torch"] = torch.__version__
    res["seconds"] = time.time() - t0
    (SETUP / "feature_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if not all(res["pass"].values()):
        raise SystemExit("feature check FAILED")


def stage_regdiag() -> None:
    """Diagnostic only (no .npy): the safetensors register token is untrained (the official .ckpt
    target_encoder has no register_tokens, see logs/hf_ckpt_vs_safetensors.json). Compare the main
    model (strict, 1 register) with a register-free model holding the 173 trained tensors."""
    import pandas as pd
    import torch
    from safetensors.torch import load_file

    from touch_probe.encoders_sparsh_ijepa import (
        WEIGHTS,
        _import_sparsh_model,
        load_encoder,
    )
    from touch_probe.features import resolve, set_fp32
    from touch_probe.preprocess import make_input

    t0 = time.time()
    set_fp32()
    enc = load_encoder("cuda")
    sd = load_file(str(WEIGHTS))
    reg = sd.pop("register_tokens")
    noreg = _import_sparsh_model().vit_base(
        img_size=224, in_chans=6, pos_embed_fn="sinusoidal", num_register_tokens=0
    )
    r = noreg.load_state_dict(sd, strict=True)
    noreg = noreg.cuda().eval()
    index = pd.read_parquet(INDEX)
    rows = np.sort(np.random.default_rng(2).choice(len(index), size=256, replace=False))
    x = torch.stack(
        [
            make_input(
                resolve(index.at[i, "frame_path"]),
                resolve(index.at[i, "km2_frame_path"]),
                resolve(index.at[i, "background_path"]),
            )
            for i in rows
        ]
    ).cuda()
    with torch.no_grad():
        a = enc(x)
        b = noreg.forward_features(x)["x_norm_patchtokens"].mean(1)
    pm = a["patch_mean"]
    cos = torch.nn.functional.cosine_similarity(pm, b, dim=1)
    rel = (pm - b).norm(dim=1) / b.norm(dim=1)
    cos_rp = torch.nn.functional.cosine_similarity(a["register"], pm, dim=1)
    res = {
        "register_token_std": float(reg.std()),
        "register_token_absmax": float(reg.abs().max()),
        "noreg_strict_missing": list(r.missing_keys),
        "noreg_strict_unexpected": list(r.unexpected_keys),
        "n_rows": len(rows),
        "rows_rng_seed": 2,
        "patch_mean_reg1_vs_reg0_cosine": {
            "mean": float(cos.mean()),
            "min": float(cos.min()),
        },
        "patch_mean_reg1_vs_reg0_rel_l2": {
            "mean": float(rel.mean()),
            "max": float(rel.max()),
        },
        "register_vs_patch_mean_cosine": {
            "mean": float(cos_rp.mean()),
            "min": float(cos_rp.min()),
        },
        "seconds": time.time() - t0,
    }
    (SETUP / "register_diag.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=["download", "smoke", "extract", "check", "regdiag"],
    )
    ap.add_argument("--num-workers", type=int, default=8)
    a = ap.parse_args()
    os.environ["HF_HOME"] = (
        (os.environ.get("OUTPUT_ROOT", ".") + "/cache/hf")
    )
    {
        "download": stage_download,
        "smoke": stage_smoke,
        "check": stage_check,
        "regdiag": stage_regdiag,
    }.get(a.stage, lambda: stage_extract(a.num_workers))()


if __name__ == "__main__":
    main()
