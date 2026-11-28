"""S2 generic extraction driver (additional encoders). Per-encoder entry points: scripts/7x_extract_<enc>.py.

  python -I scripts/7x_extract_<enc>.py --selftest      # strict load, determinism, bs1 vs bs64 (64 rows)
  python -I scripts/7x_extract_<enc>.py --full          # all 29104 rows -> outputs/R1/features/*.npy
                                                         # + outputs/setup_<enc>/{SELF_CHECK.md, EXTRACT_DONE}
Threads: OMP/MKL set by caller; DataLoader workers --workers (<=4 locally).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

WORK = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(WORK / "third_party" / "sparsh"))

import numpy as np
import torch

from touch_probe import s2_common as C
from touch_probe import s2_registry as R

TE = C.TE


def log(*a, **k):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def model_fn_factory(model):
    return lambda v, x: model(x)


def batch_from_rows(ds, rows):
    items = [ds[int(r)][0] for r in rows]
    return {v: torch.stack([it[v] for it in items]) for v in items[0]}


def selftest(name, model, variants, n_blocks, device, rows):
    C.set_fp32()
    ds = C.FrameDataset(C.load_index(), variants)
    xb = batch_from_rows(ds, rows)
    res = {"rows": [int(r) for r in rows], "variants": list(variants)}
    worst_det, worst_bs, worst_rel = 0.0, 0.0, 0.0
    shapes = {}
    for v, x in xb.items():
        x = x.to(device).float()
        a = model(x)
        b = model(x)
        for k in a:
            worst_det = max(worst_det, (a[k] - b[k]).abs().max().item())
            shapes[R.stem(name, v, k, n_blocks)] = list(a[k].shape)
        singles = [model(x[i:i + 1]) for i in range(x.shape[0])]
        for k in a:
            s = torch.cat([o[k] for o in singles])
            d = (a[k] - s).abs().max().item()
            worst_bs = max(worst_bs, d)
            worst_rel = max(worst_rel, d / max(a[k].abs().max().item(), 1e-12))
        res.setdefault("feat_absmax", {})[v] = {k: float(a[k].abs().max()) for k in a}
        res.setdefault("feat_std_over_rows", {})[v] = {k: float(a[k].std(0).mean()) for k in a}
    res.update(determinism_maxabs=worst_det, bs1_vs_bs64_maxabs=worst_bs, bs1_vs_bs64_maxrel=worst_rel,
               shapes=shapes, pass_determinism=worst_det == 0.0,
               pass_bs=worst_bs <= 1e-4 or worst_rel <= 1e-5)
    return res


def strict_info(model):
    info = {}
    for attr in ("missing_keys", "unexpected_keys", "loading_info", "filled_from_init", "n_ckpt_tensors", "ckpt_epoch"):
        if hasattr(model, attr):
            info[attr] = getattr(model, attr)
    return info


def main(name: str) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = WORK / "outputs" / f"setup_{name}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"build {name}  torch {torch.__version__}  host {platform.node()}  "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    model, variants, n_blocks = R.build(name)
    model = model.to(args.device).eval()
    si = strict_info(model)
    log("strict:", json.dumps({k: (v if not isinstance(v, list) or len(v) < 8 else f"{len(v)} keys: {v[:4]}...") for k, v in si.items()}, default=str))
    index = C.load_index()

    if args.selftest:
        avail = [i for i in range(len(index)) if os.path.exists(index.frame_path.iloc[i])
                 and os.path.exists(index.km2_frame_path.iloc[i]) and os.path.exists(index.background_path.iloc[i])]
        rng = np.random.default_rng(0)
        rows = sorted(rng.choice(avail, min(64, len(avail)), replace=False).tolist())
        st = selftest(name, model, variants, n_blocks, args.device, rows)
        st["strict"] = si
        st["build_seconds"] = time.time() - t0
        (out / "selftest.json").write_text(json.dumps(st, indent=2, default=str))
        log("selftest", json.dumps({k: st[k] for k in ("determinism_maxabs", "bs1_vs_bs64_maxabs", "pass_determinism", "pass_bs")}),
            "shapes", st["shapes"])

    if args.full:
        done = out / "EXTRACT_DONE"
        if done.exists():
            log("EXTRACT_DONE exists, skip")
            return
        index = C.load_index(check_exists=True)
        feats = C.run_extraction(index, variants, model_fn_factory(model), batch_size=args.bs,
                                 num_workers=args.workers, device=args.device, log=log)
        named = {R.stem(name, v, k, n_blocks): a for (v, k), a in feats.items()}
        ds = C.FrameDataset(index, variants)
        rows = sorted(np.random.default_rng(1).choice(len(index), 16, replace=False).tolist())
        worst, worst_rel = 0.0, 0.0
        for r in rows:
            xs = ds[r][0]
            for v, x in xs.items():
                o = model(x.unsqueeze(0).to(args.device).float())
                for k, t in o.items():
                    ref = named[R.stem(name, v, k, n_blocks)]
                    d = float(np.abs(ref[r] - t[0].float().cpu().numpy()).max())
                    worst = max(worst, d)
                    worst_rel = max(worst_rel, d / float(np.abs(ref).max()))
        order_sha = hashlib.sha256("\n".join(index.frame_id).encode()).hexdigest()
        meta = {"encoder": name, "note": R.NOTES.get(name, ""), "n_rows": len(index), "variants": list(variants),
                "strict": si, "row_recheck_rows": rows, "row_recheck_maxabs": worst, "row_recheck_maxrel": worst_rel,
                "index_frame_id_order_sha256": order_sha, "batch_size": args.bs, "workers": args.workers,
                "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "host": platform.node(),
                "precision": "fp32, TF32 off", "wall_seconds": time.time() - t0}
        st_path = out / "selftest.json"
        st = json.loads(st_path.read_text()) if st_path.exists() else {}
        meta = C.save_features(named, meta, name, log=log)
        lines = [f"# SELF_CHECK {name} (additional encoders)", "", f"- note: {meta['note']}",
                 f"- rows: {len(index)} (= index.parquet of the original package, frame_id order sha256 {order_sha[:16]}...)",
                 f"- strict load: {json.dumps(si, default=str)[:1500]}",
                 f"- selftest (64 rows): determinism max|diff| = {st.get('determinism_maxabs')}, "
                 f"bs1 vs bs64 max|diff| = {st.get('bs1_vs_bs64_maxabs')}, relative to max|feature| = {st.get('bs1_vs_bs64_maxrel')} (pass: abs<=1e-4 or rel<=1e-5: {st.get('pass_bs')})",
                 f"- row re-check (16 random rows recomputed bs=1 vs stored): max|diff| = {worst:.3g}, rel {worst_rel:.3g} (pass abs<=1e-4 or rel<=1e-5: {worst <= 1e-4 or worst_rel <= 1e-5})",
                 "- all feature files written by this encoder (only under outputs/R1/features/, no other copies or caches; listed for the §4b cleanup):"] + [f"  - {f['path']}" for f in meta["files"].values()] + ["",
                 f"- device {meta['device']} host {meta['host']}, torch {meta['torch']}, fp32 TF32 off, wall {meta['wall_seconds']:.0f}s",
                 "| file | rows | dim | sha256 |", "|---|---|---|---|"]
        for s, f in meta["files"].items():
            lines.append(f"| {f['path']} | {f['rows']} | {f['dim']} | {f['sha256']} |")
        (out / "SELF_CHECK.md").write_text("\n".join(lines) + "\n")
        if (worst > 1e-4 and worst_rel > 1e-5) or not st.get("pass_bs", False):
            (out / "EXTRACT_FAILED").write_text(f"check failed: row_recheck {worst}, selftest {st.get('pass_bs')}\n")
            raise SystemExit(3)
        done.write_text(json.dumps({s: f["path"] for s, f in meta["files"].items()}, indent=1) + "\n")
        (TE / "markers" / f"S2_{name}_EXTRACT_DONE").touch()
        log("DONE", name)


def entry(name: str) -> None:
    try:
        main(name)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
