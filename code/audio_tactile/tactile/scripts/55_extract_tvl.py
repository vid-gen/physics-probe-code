"""TVL tactile encoder ViT-B (tvl-vitb): smoke test, feature extraction, self-check.

Stages (run in order; each writes its own JSON under outputs/setup_tvl-vitb/):
  smoke   : strict load, dims, determinism (two forwards), official-TVL-class equivalence,
            preprocessing == official tacvis functions on 8 frames  -> smoke.json
  extract : all 29,104 rows of outputs/R1/features/index.parquet (read-only), variants
            inofficial / indiff / inofficialrot x pools cls / patch_mean / head, fp32
            -> outputs/R1/features/tvl-vitb_<variant>_<pool>.npy + extract_meta.json
  check   : shapes / NaN, bs=1 recompute of 64 random rows (max|diff| <= 1e-4),
            frame_id alignment of 200 random rows, sha256 -> feature_check.json + EXTRACT_DONE

Run (venv touch_tvl):
  cd <OUTPUT_ROOT>/tactile/work && \
  PYTHONPATH=src:third_party/tvl:third_party/tvl/tvl_enc \
    <OUTPUT_ROOT>/virtualenvs/touch_tvl/bin/python scripts/55_extract_tvl.py --stage smoke
  (then --stage extract, then --stage check; --stage orient = descriptive variant cosines)
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
for _p in (ROOT / "src", ROOT / "third_party/tvl", ROOT / "third_party/tvl/tvl_enc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from touch_probe import encoders_tvl as et
from touch_probe.features import resolve, set_fp32
from touch_probe.preprocess import (
    diff_image,
    read_background_rgb,
    rotate_crop,
)

FEAT = ROOT / "outputs/R1/features"
INDEX = FEAT / "index.parquet"
SETUP = ROOT / "outputs/setup_tvl-vitb"
MIN_FREE_MIB = 30 * 1024
N_EXPECTED = 29104


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_free_mib() -> int:
    out = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[0]
    )
    used, total = (int(v) for v in out.split(","))
    return total - used


def load_index() -> pd.DataFrame:
    idx = pd.read_parquet(INDEX)
    if len(idx) != N_EXPECTED or not (idx["feat_row"].to_numpy() == np.arange(len(idx))).all():
        raise RuntimeError(f"index.parquet unexpected: {len(idx)} rows")
    return idx


class TVLDataset(Dataset):
    def __init__(self, index: pd.DataFrame, variants=et.VARIANTS):
        self.fp = index["frame_path"].tolist()
        self.bg = index["background_path"].tolist()
        self.variants = tuple(variants)
        self._bg_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.fp)

    def __getitem__(self, i: int):
        bgp = self.bg[i]
        if bgp not in self._bg_cache:
            self._bg_cache[bgp] = read_background_rgb(resolve(bgp))
        xs = et.make_inputs(resolve(self.fp[i]), self._bg_cache[bgp], self.variants)
        return {v: xs[v] for v in self.variants}, i


def forward_oom_safe(enc, x: torch.Tensor, state: dict) -> dict[str, torch.Tensor]:
    """Forward in chunks of state['bs']; on CUDA OOM halve the chunk size and retry."""
    while True:
        try:
            outs = [enc(x[s : s + state["bs"]]) for s in range(0, len(x), state["bs"])]
            return {p: torch.cat([o[p] for o in outs]) for p in et.POOLS}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if state["bs"] == 1:
                raise
            state["bs"] = max(1, state["bs"] // 2)
            state["n_oom"] += 1
            log(f"CUDA OOM -> chunk size halved to {state['bs']}")


def stage_smoke(device: str) -> None:
    import tacvis
    from PIL import Image
    from tvl_enc import tvl as tvl_mod

    set_fp32()
    res: dict = {"torch": torch.__version__, "device": device}
    res["ckpt_path"] = str(et.CKPT)
    res["ckpt_sha256"] = sha256(et.CKPT)

    enc = et.load_encoder(device)
    res["missing_keys"] = enc.missing_keys
    res["unexpected_keys"] = enc.unexpected_keys
    res["n_params"] = int(sum(p.numel() for p in enc.parameters()))
    res["n_trainable_params"] = int(sum(p.numel() for p in enc.parameters() if p.requires_grad))
    res["ckpt_info"] = enc.ckpt_info
    res["backbone"] = {
        "norm": type(enc.backbone.norm).__name__,
        "fc_norm": type(enc.backbone.fc_norm).__name__,
        "global_pool": enc.backbone.global_pool,
        "num_prefix_tokens": enc.backbone.num_prefix_tokens,
        "img_size": list(enc.backbone.patch_embed.img_size),
        "head": [enc.backbone.head.in_features, enc.backbone.head.out_features],
    }

    idx = load_index()
    rows = np.sort(np.random.default_rng(0).choice(len(idx), size=8, replace=False))
    res["smoke_rows"] = rows.tolist()

    parity = {}
    xs = {v: [] for v in et.VARIANTS}
    for r in rows:
        fp = resolve(idx.at[r, "frame_path"])
        bg = read_background_rgb(resolve(idx.at[r, "background_path"]))
        ours = et.make_inputs(fp, bg)
        frame = np.array(Image.open(fp))
        ref = {
            "inofficial": tacvis.load_tactile_data(str(fp)),
            "indiff": tacvis.TAC_PREPROCESS(
                tacvis.tac_padding(Image.fromarray(diff_image(frame, bg)))
            ),
            "inofficialrot": tacvis.TAC_PREPROCESS(
                tacvis.tac_padding(Image.fromarray(rotate_crop(frame)))
            ),
        }
        for v in et.VARIANTS:
            parity.setdefault(v, []).append(bool(torch.equal(ours[v], ref[v])))
            xs[v].append(ours[v])
    res["preproc_equal_official"] = {v: all(b) for v, b in parity.items()}
    res["preproc_n_frames"] = len(rows)
    res["input_stats"] = {
        v: {
            "shape": list(torch.stack(xs[v]).shape),
            "mean": float(torch.stack(xs[v]).mean()),
            "std": float(torch.stack(xs[v]).std()),
        }
        for v in et.VARIANTS
    }

    det = {}
    for v in et.VARIANTS:
        x = torch.stack(xs[v]).to(device)
        o1, o2 = enc(x), enc(x)
        det[v] = {p: float((o1[p] - o2[p]).abs().max()) for p in et.POOLS}
        res.setdefault("dims", {})[v] = {p: list(o1[p].shape) for p in et.POOLS}
        res.setdefault("finite", {})[v] = all(bool(torch.isfinite(o1[p]).all()) for p in et.POOLS)
    res["two_forward_maxabsdiff"] = det

    official = tvl_mod.TVL(
        active_modalities=[tvl_mod.ModalityType.TACTILE, tvl_mod.ModalityType.TEXT],
        tactile_model=et.TACTILE_MODEL,
        clip_pretrain_data=None,
    )
    ck = torch.load(str(et.CKPT), map_location="cpu", weights_only=False)
    mk, uk = official.load_state_dict(ck["model"], strict=False)
    official.to(device).eval()
    res["official_tvl_load"] = {
        "unexpected": list(uk),
        "n_missing": len(mk),
        "missing_all_clip": all(k.startswith("clip.") for k in mk),
    }
    x = torch.stack(xs["inofficial"]).to(device)
    with torch.no_grad():
        off = official({tvl_mod.ModalityType.TACTILE: x})[tvl_mod.ModalityType.TACTILE]
    ours = enc(x)["head"]
    ours = ours / torch.norm(ours, dim=1, keepdim=True)
    res["official_tvl_tactile_vs_ours_head_l2norm_maxabsdiff"] = float((off - ours).abs().max())
    del official

    ok = (
        not res["missing_keys"]
        and not res["unexpected_keys"]
        and all(res["preproc_equal_official"].values())
        and all(d == 0.0 for v in det.values() for d in v.values())
        and all(res["finite"].values())
        and res["official_tvl_tactile_vs_ours_head_l2norm_maxabsdiff"] <= 1e-5
        and res["official_tvl_load"]["unexpected"] == []
    )
    res["SMOKE_PASS"] = bool(ok)
    (SETUP / "smoke.json").write_text(json.dumps(res, indent=2, default=str))
    log(json.dumps(res, indent=2, default=str))
    if not ok:
        raise SystemExit("SMOKE FAILED")


def stage_extract(device: str, batch_size: int, num_workers: int) -> None:
    set_fp32()
    if batch_size > 64:
        raise ValueError("batch_size must be <= 64")
    free = gpu_free_mib()
    log(f"GPU free {free} MiB")
    if free < MIN_FREE_MIB:
        raise SystemExit(f"GPU free {free} MiB < {MIN_FREE_MIB} MiB; not starting")
    idx = load_index()
    n = len(idx)
    enc = et.load_encoder(device)
    feats = {
        (v, p): np.full((n, et.DIM), np.nan, dtype=np.float32)
        for v in et.VARIANTS
        for p in et.POOLS
    }
    dl = DataLoader(
        TVLDataset(idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    seen = np.zeros(n, dtype=np.int32)
    state = {"bs": batch_size, "n_oom": 0}
    gpu_s = 0.0
    t0 = time.time()
    for b, (xb, ib) in enumerate(dl):
        ib = ib.numpy()
        for v in et.VARIANTS:
            x = xb[v].to(device, non_blocking=True).float()
            torch.cuda.synchronize()
            ts = time.time()
            out = forward_oom_safe(enc, x, state)
            torch.cuda.synchronize()
            gpu_s += time.time() - ts
            for p in et.POOLS:
                feats[(v, p)][ib] = out[p].float().cpu().numpy()
        seen[ib] += 1
        if b % 50 == 0 or b == len(dl) - 1:
            log(f"batch {b + 1}/{len(dl)}  elapsed {time.time() - t0:.1f}s  chunk_bs {state['bs']}")
    wall = time.time() - t0
    if not (seen == 1).all():
        raise RuntimeError(f"rows processed != once: {np.bincount(seen)}")
    files = {}
    for (v, p), arr in feats.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in {v}/{p}")
        path = FEAT / et.FeatureFile(v, p).name
        np.save(path, arr)
        files[f"{v}/{p}"] = {"path": str(path), "shape": list(arr.shape), "dtype": str(arr.dtype)}
        log(f"saved {path} {arr.shape}")
    meta = {
        "n_rows": n,
        "index_sha256": sha256(INDEX),
        "processed_frame_path_sha256": hashlib.sha256(
            "\n".join(idx["frame_path"].tolist()).encode()
        ).hexdigest(),
        "batch_size": batch_size,
        "final_chunk_bs": state["bs"],
        "n_oom_retries": state["n_oom"],
        "num_workers": num_workers,
        "wall_seconds": wall,
        "gpu_forward_seconds": gpu_s,
        "gpu_free_mib_at_start": free,
        "precision": "fp32 (allow_tf32=False for matmul and cudnn)",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "files": files,
    }
    (SETUP / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta, indent=2))


def stage_check(device: str) -> None:
    set_fp32()
    idx = load_index()
    man = pd.read_parquet(ROOT / "outputs/R1/manifest.parquet").reset_index(drop=True)
    res: dict = {"n_index": len(idx)}
    arrays = {}
    for v in et.VARIANTS:
        for p in et.POOLS:
            path = FEAT / et.FeatureFile(v, p).name
            arr = np.load(path)
            arrays[(v, p)] = arr
            res.setdefault("arrays", {})[f"{v}/{p}"] = {
                "path": str(path),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "n_nan": int(np.isnan(arr).sum()),
                "all_finite": bool(np.isfinite(arr).all()),
                "mean_row_norm": float(np.linalg.norm(arr, axis=1).mean()),
                "n_unique_rows_first1000": len(np.unique(arr[:1000], axis=0)),
                "sha256": sha256(path),
            }

    rows = np.sort(np.random.default_rng(0).choice(len(idx), size=64, replace=False))
    enc = et.load_encoder(device)
    ds = TVLDataset(idx)
    diffs = {f"{v}/{p}": 0.0 for v in et.VARIANTS for p in et.POOLS}
    for r in rows:
        xs, _ = ds[int(r)]
        for v in et.VARIANTS:
            out = enc(xs[v].unsqueeze(0).to(device))
            for p in et.POOLS:
                d = float(np.abs(out[p].cpu().numpy()[0] - arrays[(v, p)][r]).max())
                diffs[f"{v}/{p}"] = max(diffs[f"{v}/{p}"], d)
    res["recompute_rows"] = rows.tolist()
    res["recompute_bs1_maxabsdiff"] = diffs
    res["recompute_max_overall"] = max(diffs.values())

    rows2 = np.sort(np.random.default_rng(1).choice(len(idx), size=200, replace=False))
    sub = idx.iloc[rows2]
    msub = man.iloc[sub["manifest_row"].to_numpy()]
    same_id = (sub["frame_id"].to_numpy() == msub["frame_id"].to_numpy()).all()
    same_path = (sub["frame_path"].to_numpy() == msub["frame_path"].to_numpy()).all()
    path_ok = all(
        fp.endswith(
            f"material_{fid.split('/')[0]}/tactile_data/position_{fid.split('/')[1][1:]}"
            f"/sensor_{fid.split('/')[2][1:]}/contact_frames/{fid.split('/')[3]}"
        )
        for fid, fp in zip(sub["frame_id"], sub["frame_path"])
    )
    meta = json.loads((SETUP / "extract_meta.json").read_text())
    res["align_rows"] = rows2.tolist()
    res["align_frame_id_eq_manifest"] = bool(same_id)
    res["align_frame_path_eq_manifest"] = bool(same_path)
    res["align_frame_id_consistent_with_path"] = bool(path_ok)
    res["index_sha256"] = sha256(INDEX)

    ok = (
        all(a["shape"] == [N_EXPECTED, et.DIM] and a["all_finite"] for a in res["arrays"].values())
        and res["recompute_max_overall"] <= 1e-4
        and same_id
        and same_path
        and path_ok
    )
    res["CHECK_PASS"] = bool(ok)
    (SETUP / "feature_check.json").write_text(json.dumps(res, indent=2))
    log(
        json.dumps(
            {k: v for k, v in res.items() if k not in ("recompute_rows", "align_rows")}, indent=2
        )
    )
    if not ok:
        raise SystemExit("CHECK FAILED")

    lines = [
        f"encoder: {et.ENC_NAME}",
        f"weights: {et.CKPT} sha256={et.CKPT_SHA256}",
        f"index: {INDEX} sha256={res['index_sha256']} rows={len(idx)}",
        "main files: variants inofficial, indiff x pools cls, patch_mean",
        "supplementary files: pool head (both variants); variant inofficialrot (3 pools)",
    ]
    for v in et.VARIANTS:
        for p in et.POOLS:
            a = res["arrays"][f"{v}/{p}"]
            tag = "main" if (v in et.MAIN_VARIANTS and p in et.MAIN_POOLS) else "supplementary"
            lines.append(
                f"{tag}\t{a['path']}\tsha256={a['sha256']}\trows={a['shape'][0]}\tdim={a['shape'][1]}"
                f"\tdtype={a['dtype']}"
            )
    lines.append(f"recompute_bs1_maxabsdiff_overall={res['recompute_max_overall']:.3e}")
    lines.append(f"written {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    (SETUP / "EXTRACT_DONE").write_text("\n".join(lines) + "\n")
    log("EXTRACT_DONE written")


def _rowcos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def stage_orient() -> None:
    """Per-row cosine between input variants (raw and globally centred), from the cached .npy."""
    idx = load_index()
    res: dict = {"n_rows": len(idx), "pairs": {}}
    pairs = [("inofficial", "inofficialrot"), ("inofficialrot", "indiff"), ("inofficial", "indiff")]
    for p in et.POOLS:
        arrs = {
            v: np.load(FEAT / et.FeatureFile(v, p).name).astype(np.float64) for v in et.VARIANTS
        }
        for a, b in pairs:
            raw = _rowcos(arrs[a], arrs[b])
            cen = _rowcos(arrs[a] - arrs[a].mean(0), arrs[b] - arrs[b].mean(0))
            res["pairs"][f"{a}~{b}/{p}"] = {
                "cos_mean": float(raw.mean()),
                "cos_p05": float(np.quantile(raw, 0.05)),
                "centred_cos_mean": float(cen.mean()),
                "centred_cos_p05": float(np.quantile(cen, 0.05)),
            }
    res["note"] = (
        "centred = each variant minus its own mean over the 29,104 rows; describes how much the "
        "90-degree orientation choice (inofficial vs inofficialrot) and background subtraction "
        "(inofficialrot vs indiff) change the features. Descriptive only, no labels used."
    )
    (SETUP / "orientation_check.json").write_text(json.dumps(res, indent=2))
    log(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "extract", "check", "orient"], required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    SETUP.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    if a.stage == "smoke":
        stage_smoke(a.device)
    elif a.stage == "extract":
        stage_extract(a.device, a.batch_size, a.num_workers)
    elif a.stage == "check":
        stage_check(a.device)
    else:
        stage_orient()


if __name__ == "__main__":
    main()
