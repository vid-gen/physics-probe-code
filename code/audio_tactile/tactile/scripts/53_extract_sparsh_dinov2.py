"""sparsh-dinov2-base: smoke test, IN-main feature extraction, self-check, EXTRACT_DONE.


Sub-commands (run in the encoder's own venv):
  smoke   -> outputs/setup_sparsh-dinov2-base/smoke.json
  extract -> outputs/R1/features/sparsh-dinov2-base_inmain_{patch_mean,register}.npy (fp32,
             rows = outputs/R1/features/index.parquet rows, 29,104) +
             outputs/setup_sparsh-dinov2-base/{extract_meta.json, extract_rows.parquet}
  check   -> outputs/setup_sparsh-dinov2-base/feature_check.json
             (bs=1 recompute of 64 random rows, bs=64 recompute of 200 random rows, frame_id
             alignment of the same 200 rows, NaN / shape checks)
  done    -> outputs/setup_sparsh-dinov2-base/EXTRACT_DONE (path, sha256, shape per .npy)

Run:
  cd <OUTPUT_ROOT>/tactile/work && \
  PYTHONPATH=src:third_party/sparsh <OUTPUT_ROOT>/virtualenvs/touch_sparsh_dinov2/bin/python \
    scripts/53_extract_sparsh_dinov2.py {smoke|extract|check|done}

Shared inputs are read only (index.parquet, manifest.parquet, preprocess.py, features.py);
features.extract() is NOT used because it rewrites the shared index.parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
for _p in (ROOT / "src", ROOT / "third_party" / "sparsh"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from touch_probe import encoders_sparsh_dinov2 as E
from touch_probe.features import InMainDataset, set_fp32
from touch_probe.preprocess import make_input

FEAT = ROOT / "outputs/R1/features"
INDEX = FEAT / "index.parquet"
MANIFEST = ROOT / "outputs/R1/manifest.parquet"
SETUP = ROOT / f"outputs/setup_{E.NAME}"
N_ROWS = 29104
MIN_FREE_MIB = 30 * 1024
MAX_BS = 64


def feat_path(pool: str) -> Path:
    return FEAT / f"{E.NAME}_inmain_{pool}.npy"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.strip().splitlines()[0])


def wait_for_gpu(log, max_wait_s: int = 1800) -> int:
    t0 = time.time()
    while True:
        free = gpu_free_mib()
        if free >= MIN_FREE_MIB:
            log(f"nvidia-smi free {free} MiB >= {MIN_FREE_MIB} MiB -> start")
            return free
        if time.time() - t0 > max_wait_s:
            raise RuntimeError(f"GPU free memory {free} MiB < {MIN_FREE_MIB} MiB for {max_wait_s}s")
        log(f"nvidia-smi free {free} MiB < {MIN_FREE_MIB} MiB, waiting 60 s")
        time.sleep(60)


def pick_workers() -> int:
    load1 = os.getloadavg()[0]
    return 4 if load1 > 100 else 8


def log_fn(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(path, "a") as fh:
            fh.write(line + "\n")

    return log


def run_with_oom_retry(enc, x: torch.Tensor, bs: int, log) -> tuple[dict, int, int]:
    """Forward x in chunks of bs; on CUDA OOM halve bs and retry. Returns (out, bs, n_oom)."""
    n_oom = 0
    while True:
        try:
            outs = {p: [] for p in E.POOLS}
            for s in range(0, x.shape[0], bs):
                o = enc(x[s : s + bs])
                for p in E.POOLS:
                    outs[p].append(o[p].float().cpu())
            return {p: torch.cat(v).numpy() for p, v in outs.items()}, bs, n_oom
        except torch.cuda.OutOfMemoryError:
            n_oom += 1
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"CUDA OOM -> batch size halved to {bs}")


def cmd_smoke(args) -> None:
    set_fp32()
    t0 = time.time()
    res: dict = {"encoder": E.NAME, "hf_repo": E.HF_REPO, "hf_revision": E.HF_REVISION}
    res["weights"] = str(E.WEIGHTS.relative_to(ROOT))
    res["weights_sha256"] = sha256_file(E.WEIGHTS)
    res["weights_sha256_expected"] = E.WEIGHTS_SHA256
    sd = E.load_state_dict()
    res["gpu_free_mib_before"] = gpu_free_mib()

    enc = E.SparshDinov2Encoder(with_masktoken=True, sd=sd).cuda().eval()
    res["inferred_config"] = enc.load_info["config"]
    res["strict_true_load_ok"] = True
    res["missing_keys"] = enc.missing_keys
    res["unexpected_keys"] = enc.unexpected_keys
    msd = enc.backbone.state_dict()
    res["model_state_keys_equal_ckpt_keys"] = sorted(msd) == sorted(sd)
    res["max_abs_param_minus_ckpt"] = max(
        float((msd[k].detach().cpu().float() - sd[k].float()).abs().max()) for k in sd
    )
    res["n_params"] = int(sum(p.numel() for p in enc.backbone.parameters()))
    res["n_params_excl_masktoken"] = res["n_params"] - int(sd["masktoken"].numel())
    tm = E._import_sparsh_model()
    fresh = tm.vit_base(img_size=224, in_chans=6, pos_embed_fn="sinusoidal", num_register_tokens=1)
    res["frequency_bands_init_minus_ckpt"] = float(
        (fresh.pos_embed.frequency_bands - sd["pos_embed.frequency_bands"]).abs().max()
    )
    res["layerscale_gamma_stats"] = {
        k: {"mean": float(sd[k].mean()), "min": float(sd[k].min()), "max": float(sd[k].max())}
        for k in ("blocks.0.ls1.gamma", "blocks.0.ls2.gamma", "blocks.11.ls1.gamma",
                  "blocks.11.ls2.gamma")
    }
    res["masktoken_stats"] = {
        "shape": list(sd["masktoken"].shape),
        "abs_mean": float(sd["masktoken"].abs().mean()),
        "norm": float(sd["masktoken"].norm()),
    }

    g = torch.Generator().manual_seed(0)
    x_rand = torch.rand(2, 6, 224, 224, generator=g)
    idx = pd.read_parquet(INDEX)
    x_real = torch.stack([
        make_input(idx.at[r, "frame_path"], idx.at[r, "km2_frame_path"], idx.at[r, "background_path"])
        for r in (0, 1000)
    ])
    res["real_input_rows"] = [0, 1000]
    res["real_input_shape"] = list(x_real.shape)
    res["real_input_range"] = [float(x_real.min()), float(x_real.max())]

    alt = E.SparshDinov2Encoder(with_masktoken=False, sd=sd).cuda().eval()
    res["alt_plain_vit_base_missing"] = alt.missing_keys
    res["alt_plain_vit_base_unexpected"] = alt.unexpected_keys
    out = {}
    for tag, x in (("random", x_rand), ("real", x_real)):
        x = x.cuda()
        with torch.no_grad():
            ff = enc.backbone.forward_features(x)
        o1, o2, oa = enc(x), enc(x), alt(x)
        with torch.no_grad():
            saved = enc.backbone.masktoken.data.clone()
            enc.backbone.masktoken.data.normal_(generator=torch.Generator("cuda").manual_seed(1))
            op = enc(x)
            enc.backbone.masktoken.data.copy_(saved)
        out[tag] = {
            "x_norm_patchtokens_shape": list(ff["x_norm_patchtokens"].shape),
            "x_norm_regtokens_shape": list(ff["x_norm_regtokens"].shape),
            "pool_shapes": {p: list(o1[p].shape) for p in E.POOLS},
            "repeat_forward_maxdiff": {p: float((o1[p] - o2[p]).abs().max()) for p in E.POOLS},
            "plain_vit_base_vs_masktoken_model_maxdiff": {
                p: float((o1[p] - oa[p]).abs().max()) for p in E.POOLS
            },
            "masktoken_perturbed_maxdiff": {p: float((o1[p] - op[p]).abs().max()) for p in E.POOLS},
            "finite": all(bool(torch.isfinite(o1[p]).all()) for p in E.POOLS),
            "row_norms": {p: o1[p].norm(dim=1).tolist() for p in E.POOLS},
        }
    res["forward"] = out
    res["seconds"] = time.time() - t0
    res["torch"] = torch.__version__
    res["device"] = torch.cuda.get_device_name(0)
    fwd = out.values()
    res["PASS"] = bool(
        not res["missing_keys"] and not res["unexpected_keys"]
        and res["model_state_keys_equal_ckpt_keys"]
        and res["max_abs_param_minus_ckpt"] == 0.0
        and all(o["pool_shapes"] == {p: [2, E.DIM] for p in E.POOLS} for o in fwd)
        and all(max(o["repeat_forward_maxdiff"].values()) == 0.0 for o in fwd)
        and all(max(o["plain_vit_base_vs_masktoken_model_maxdiff"].values()) == 0.0 for o in fwd)
        and all(max(o["masktoken_perturbed_maxdiff"].values()) == 0.0 for o in fwd)
        and all(o["finite"] for o in fwd)
    )
    SETUP.mkdir(parents=True, exist_ok=True)
    (SETUP / "smoke.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


class _RowDataset(InMainDataset):
    """InMainDataset that also returns the frame_path it actually read (alignment record)."""

    def __getitem__(self, i: int):
        x, j = super().__getitem__(i)
        return x, j, self.fk[i]


def cmd_extract(args) -> None:
    log = log_fn(SETUP / "logs" / "53_extract.log")
    set_fp32()
    t_script = time.time()
    idx = pd.read_parquet(INDEX)
    n = len(idx)
    if n != N_ROWS or not (idx["feat_row"].to_numpy() == np.arange(n)).all():
        raise RuntimeError(f"index.parquet unexpected: n={n}")
    if args.limit:
        idx = idx.iloc[: args.limit].copy()
        n = len(idx)
    free0 = wait_for_gpu(log)
    nw = pick_workers() if args.num_workers is None else args.num_workers
    log(f"rows {n}  batch {args.batch_size}  num_workers {nw}  load1 {os.getloadavg()[0]:.1f}")
    enc = E.load_encoder("cuda")
    if enc.missing_keys or enc.unexpected_keys:
        raise RuntimeError("strict load produced missing/unexpected keys")
    feats = {p: np.full((n, E.DIM), np.nan, dtype=np.float32) for p in E.POOLS}
    seen_path = np.empty(n, dtype=object)
    seen = np.zeros(n, dtype=bool)
    dl = DataLoader(_RowDataset(idx), batch_size=args.batch_size, shuffle=False,
                    num_workers=nw, pin_memory=True)
    bs, n_oom, gpu_t = args.batch_size, 0, 0.0
    t0 = time.time()
    for b, (x, rows, paths) in enumerate(dl):
        x = x.to("cuda", non_blocking=True).float()
        rows = rows.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out, bs, k = run_with_oom_retry(enc, x, bs, log)
        torch.cuda.synchronize()
        gpu_t += time.time() - ts
        n_oom += k
        for p in E.POOLS:
            feats[p][rows] = out[p]
        seen[rows] = True
        seen_path[rows] = list(paths)
        if b % 50 == 0 or b == len(dl) - 1:
            log(f"batch {b + 1}/{len(dl)}  elapsed {time.time() - t0:.1f}s  bs {bs}")
    wall = time.time() - t0
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    out_dir = Path(args.out_dir) if args.out_dir else FEAT
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for p, arr in feats.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in {p}")
        f = out_dir / f"{E.NAME}_inmain_{p}.npy"
        np.save(f, arr)
        files[p] = {"path": str(f), "shape": list(arr.shape), "dtype": str(arr.dtype),
                    "sha256": sha256_file(f)}
        log(f"wrote {f} {arr.shape}")
    side_dir = SETUP if not args.out_dir else out_dir
    pd.DataFrame({"feat_row": np.arange(n), "frame_path_read": seen_path.astype(str)}).to_parquet(
        side_dir / "extract_rows.parquet", index=False
    )
    meta = {
        "encoder": E.NAME, "n_rows": n, "batch_size_start": args.batch_size,
        "batch_size_end": bs, "n_oom_events": n_oom, "num_workers": nw,
        "gpu_free_mib_at_start": free0, "wall_seconds_loop": wall,
        "gpu_forward_seconds": gpu_t, "wall_seconds_script": time.time() - t_script,
        "files": files, "index_parquet_sha256": sha256_file(INDEX),
        "weights_sha256": E.WEIGHTS_SHA256, "precision": "fp32 (TF32 disabled)",
        "input": "IN-main [diff(k), diff(k-2)] 6x224x224 via touch_probe.preprocess.make_input",
        "load_info": {k: v for k, v in enc.load_info.items() if k != "config"},
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
    }
    (side_dir / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps({k: meta[k] for k in ("n_rows", "wall_seconds_loop", "gpu_forward_seconds",
                                          "n_oom_events", "batch_size_end")}))


_FID_RE = re.compile(
    r"material_(\d+)/tactile_data/position_(\d+)/sensor_(\d+)/contact_frames/([^/]+)$"
)


def path_to_frame_id(path: str) -> str:
    """.../material_<m>/tactile_data/position_<p>/sensor_<s>/contact_frames/<f> -> m/p<p>/s<s>/f"""
    m = _FID_RE.search(path)
    if m is None:
        raise ValueError(f"unexpected frame path {path}")
    return f"{m.group(1)}/p{m.group(2)}/s{m.group(3)}/{m.group(4)}"


def cmd_check(args) -> None:
    set_fp32()
    t0 = time.time()
    idx = pd.read_parquet(INDEX)
    man = pd.read_parquet(MANIFEST).reset_index(drop=True)
    side = pd.read_parquet(SETUP / "extract_rows.parquet")
    arrs = {p: np.load(feat_path(p)) for p in E.POOLS}
    res: dict = {"encoder": E.NAME, "n_index": len(idx)}
    res["arrays"] = {
        p: {"path": str(feat_path(p).relative_to(ROOT)), "shape": list(a.shape),
            "dtype": str(a.dtype), "n_nan": int(np.isnan(a).sum()),
            "finite": bool(np.isfinite(a).all()),
            "mean_row_norm": float(np.linalg.norm(a, axis=1).mean()),
            "n_unique_rows_first1000": len(np.unique(a[:1000], axis=0))}
        for p, a in arrs.items()
    }
    res["shape_ok"] = all(a.shape == (N_ROWS, E.DIM) and a.dtype == np.float32
                          for a in arrs.values())
    res["no_nan"] = all(v["n_nan"] == 0 and v["finite"] for v in res["arrays"].values())
    res["sidecar_all_rows_match_index_frame_path"] = bool(
        (side["frame_path_read"].to_numpy() == idx["frame_path"].to_numpy()).all()
    )
    rng = np.random.default_rng(0)
    rows200 = np.sort(rng.choice(len(idx), size=200, replace=False))
    rows64 = np.sort(rng.choice(len(idx), size=64, replace=False))
    sub = idx.iloc[rows200]
    man_fid = man["frame_id"].to_numpy()[sub["manifest_row"].to_numpy()]
    side_fp = side["frame_path_read"].to_numpy()[rows200]
    res["align200"] = {
        "rows": rows200.tolist(),
        "frame_id_index_eq_manifest": bool((sub["frame_id"].to_numpy() == man_fid).all()),
        "frame_path_read_eq_index": bool((side_fp == sub["frame_path"].to_numpy()).all()),
        "frame_id_from_path_read_eq_index": bool(all(
            path_to_frame_id(fp) == fid for fp, fid in zip(side_fp, sub["frame_id"])
        )),
    }
    enc = E.load_encoder("cuda")

    def inputs(rows):
        return torch.stack([
            make_input(idx.at[r, "frame_path"], idx.at[r, "km2_frame_path"],
                       idx.at[r, "background_path"])
            for r in rows
        ])

    x = inputs(rows200)
    d64 = dict.fromkeys(E.POOLS, 0.0)
    for s in range(0, len(rows200), 64):
        o = enc(x[s : s + 64].cuda())
        for p in E.POOLS:
            d64[p] = max(d64[p], float(np.abs(o[p].cpu().numpy() - arrs[p][rows200[s : s + 64]]).max()))
    res["align200"]["recompute_bs64_maxabsdiff"] = d64
    x = inputs(rows64)
    d1 = dict.fromkeys(E.POOLS, 0.0)
    for j, r in enumerate(rows64):
        o = enc(x[j : j + 1].cuda())
        for p in E.POOLS:
            d1[p] = max(d1[p], float(np.abs(o[p].cpu().numpy()[0] - arrs[p][r]).max()))
    res["recompute_bs1_rows"] = rows64.tolist()
    res["recompute_bs1_maxabsdiff"] = d1
    res["tolerance"] = 1e-4
    res["PASS"] = bool(
        res["shape_ok"] and res["no_nan"] and res["sidecar_all_rows_match_index_frame_path"]
        and res["align200"]["frame_id_index_eq_manifest"]
        and res["align200"]["frame_path_read_eq_index"]
        and res["align200"]["frame_id_from_path_read_eq_index"]
        and max(d64.values()) <= 1e-4 and max(d1.values()) <= 1e-4
    )
    res["seconds"] = time.time() - t0
    (SETUP / "feature_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("recompute_bs1_rows",)},
                     indent=2, default=str)[:4000])


def cmd_done(args) -> None:
    lines = [f"encoder: {E.NAME}", f"weights_sha256: {E.WEIGHTS_SHA256}",
             f"index_parquet_sha256: {sha256_file(INDEX)}",
             f"written: {time.strftime('%Y-%m-%dT%H:%M:%S')}",
             "path\tsha256\trows\tdim\tdtype"]
    for p in E.POOLS:
        f = feat_path(p)
        a = np.load(f, mmap_mode="r")
        lines.append(f"{f.relative_to(ROOT)}\t{sha256_file(f)}\t{a.shape[0]}\t{a.shape[1]}\t{a.dtype}")
    (SETUP / "EXTRACT_DONE").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    pe = sub.add_parser("extract")
    pe.add_argument("--batch-size", type=int, default=MAX_BS)
    pe.add_argument("--num-workers", type=int, default=None)
    pe.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    pe.add_argument("--out-dir", default="", help="debug: write elsewhere (not outputs/R1)")
    sub.add_parser("check")
    sub.add_parser("done")
    args = ap.parse_args()
    if getattr(args, "batch_size", 1) > MAX_BS:
        raise SystemExit(f"batch size must be <= {MAX_BS}")
    if getattr(args, "limit", 0) and not getattr(args, "out_dir", ""):
        raise SystemExit("--limit requires --out-dir (never write partial features to outputs/R1)")
    {"smoke": cmd_smoke, "extract": cmd_extract, "check": cmd_check, "done": cmd_done}[args.cmd](args)


if __name__ == "__main__":
    main()
