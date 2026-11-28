#!/usr/bin/env python
"""v2_fair unified feature-extraction entry point (fair re-run protocol v1.0, sections 1 and 6.2).

For one model and one or more tasks (mass136 / abo_material / paco_material):
  1. read the task sample table (common.load_task_table; order = manifest, identical for all models);
  2. a DataLoader (num_workers <= 4) does PIL decoding + letterbox (white background, aspect ratio kept) + resize
     to spec.side_for(task) on the CPU;
  3. for every batch: for each sigma in spec.sigmas_for(task) and each noise sample k (K=1 when sigma is None/0) call
     ``extractor.extract(x, sigma, seed)`` once -- one forward pass returns the token grids of all candidate positions;
  4. pooling (mass = soft-occupancy weighted; material = hard 0.5 threshold with fallback), averaged over the K draws,
     shards written per key;
  5. once all shards are done they are merged into features/v2_fair/<task>/<model>/<key>/{features.npz,index.parquet,meta.json,DONE}.
Idempotent: a key that is already DONE or a (key, part) shard that is already .done is skipped; use --part i/n to
split the work across several processes/jobs.

Usage (single local GPU, OMP/MKL=4)::

    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src \\
      MASS_PROBE_ROOT=$DATA_ROOT \\
      python scripts/v2_fair/00_extract.py --model dinov3_vitl16 --task mass136 abo_material paco_material

    # smoke test (written to features/v2_fair_smoke/ by default): --limit 20
    # only some positions (e.g. only the last layer for regression checks): --positions L24
    # unregistered model for tests: --model mass_probe.v2_fair.models._fake:fake_vit_tiny
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from mass_probe.v2_fair import common as C
from mass_probe.v2_fair import registry


def _resolve_model(name: str):
    """Registry model name, or "module:spec_name" (for tests; the module must export SPECS and build)."""
    if ":" in name:
        modname, spec_name = name.split(":", 1)
        mod = importlib.import_module(modname)
        return mod.SPECS[spec_name], mod
    return registry.get_spec(name), registry.module_of(name)


def _parse_part(s: str) -> Tuple[int, int]:
    i, n = s.split("/")
    i, n = int(i), int(n)
    if n < 1 or not (0 <= i < n):
        raise argparse.ArgumentTypeError(f"--part must be i/n with 0 <= i < n, got {s}")
    return i, n


def _versions() -> Dict[str, Any]:
    out = {"python": platform.python_version(), "torch": torch.__version__}
    for m in ("transformers", "torchvision", "diffusers", "numpy"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            pass
    return out


def _code_sha(mod) -> Dict[str, str]:
    files = {"common.py": Path(C.__file__), "00_extract.py": Path(__file__)}
    mf = getattr(mod, "__file__", None)
    if mf:
        files[Path(mf).name] = Path(mf)
    return {k: C.file_sha256(v) for k, v in files.items() if v.exists()}


class _KeyAccumulator:
    """Per-row results of one key (position, sigma) on this shard (in the row order of the shard)."""

    def __init__(self, n_rows: int, task: str):
        self.n = n_rows
        self.task = task
        self.arrays: Dict[str, np.ndarray] = {}
        self.stats = {
            "valid": np.zeros(n_rows, dtype=bool),
            "n_hard": np.zeros(n_rows, dtype=np.int32),
            "occ_sum": np.zeros(n_rows, dtype=np.float32),
        }

    def put(self, rep: str, local_rows: np.ndarray, values: np.ndarray) -> None:
        if rep not in self.arrays:
            self.arrays[rep] = np.zeros((self.n, values.shape[1]), dtype=np.float32)
        self.arrays[rep][local_rows] = values

    def finish(self, global_rows: np.ndarray) -> Dict[str, np.ndarray]:
        out = {"rows": global_rows.astype(np.int64)}
        out.update(self.arrays)
        out.update(self.stats)
        return out


def run_task(spec, mod, extractor, task: str, args, meta_common: Dict[str, Any]) -> Dict[str, Any]:
    table = C.load_task_table(task, limit=args.limit)
    part, n_parts = args.part
    bs = args.batch_size or spec.batch_for(task)
    groups = table.part_groups(part, n_parts, batch=bs)
    sigmas = spec.sigmas_for(task)
    positions = list(spec.positions) if not args.positions else [p for p in spec.positions if p in args.positions]
    if args.positions and len(positions) != len(args.positions):
        missing = sorted(set(args.positions) - set(spec.positions))
        raise SystemExit(f"--positions {missing} not in spec.positions {spec.positions}")
    keys = [(p, s, C.key_name(p, s)) for s in sigmas for p in positions]
    out_root = Path(args.out_root)
    side = spec.side_for(task)

    todo = [
        (p, s, k)
        for (p, s, k) in keys
        if not C.key_done(out_root, task, spec.name, k)
        and not Path(str(C.part_path(out_root, task, spec.name, k, part, n_parts)) + ".done").exists()
    ]
    report: Dict[str, Any] = {"task": task, "n_rows_total": len(table.df), "part": f"{part}/{n_parts}", "keys": [k for *_, k in keys]}
    if not todo:
        print(f"[00_extract] {spec.name}/{task} part {part}/{n_parts}: all {len(keys)} keys already done -> skip", flush=True)
    else:
        rows_in_part = np.asarray([r for g in groups for r in g], dtype=np.int64)
        local_of = {int(r): i for i, r in enumerate(rows_in_part)}
        accs = {k: _KeyAccumulator(len(rows_in_part), task) for (_p, _s, k) in todo}
        todo_sigmas = sorted({s for (_p, s, _k) in todo}, key=lambda v: -1.0 if v is None else v)
        print(
            f"[00_extract] {spec.name}/{task} part {part}/{n_parts}: {len(rows_in_part)} rows / {len(groups)} images, "
            f"side={side}, keys todo={len(todo)}/{len(keys)}, sigmas={todo_sigmas}",
            flush=True,
        )
        ds = C.GroupDataset(table, groups, side, spec.resize)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=bs, shuffle=False, num_workers=args.num_workers, collate_fn=C.collate_groups,
            pin_memory=False, persistent_workers=False, prefetch_factor=4 if args.num_workers > 0 else None,
        )
        load_errors: List[Dict[str, Any]] = []
        internal_k = bool(getattr(extractor, "internal_k_average", False))
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        n_img = 0
        grid_shapes: Dict[str, List[int]] = {}
        for bi, items in enumerate(dl):
            for it in items:
                load_errors.extend(it["errors"])
            good = [it for it in items if it["x"] is not None]
            if not good:
                continue
            x = torch.stack([it["x"] for it in good]).to(device, non_blocking=True)
            if task == "mass136":
                masks = torch.stack([it["masks"][0] for it in good]).to(device)
            else:
                masks_list = [it["masks"].to(device) for it in good]
            wcache: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for sigma in todo_sigmas:
                pos_here = [(p, k) for (p, s, k) in todo if s == sigma]
                seeds = spec.seeds_for(sigma)
                if internal_k and seeds != [None]:
                    seeds = [None]
                sums: Dict[Tuple[str, str], torch.Tensor] = {}
                stats_once: Dict[str, Dict[str, torch.Tensor]] = {}
                for seed in seeds:
                    grids = extractor.extract(x, sigma=sigma, seed=seed)
                    glob = getattr(extractor, "last_globals", None) or {}
                    for p, k in pos_here:
                        if p not in grids:
                            raise RuntimeError(f"extractor returned no grid for position {p!r} (got {sorted(grids)})")
                        g = grids[p]
                        grid_shapes[p] = list(g.shape[1:])
                        if g.shape[0] != x.shape[0]:
                            raise RuntimeError(f"{p}: batch {g.shape[0]} != {x.shape[0]}")
                        if side % g.shape[1] or side % g.shape[2]:
                            raise RuntimeError(f"{p}: grid {tuple(g.shape[1:3])} does not divide side {side}")
                        if task == "mass136":
                            res = C.mass_soft_pool(g, masks)
                            vecs = {"target_mask": res["target_mask"], "mean": res["mean"]}
                            if p in glob:
                                vecs["cls"] = glob[p].to(torch.float32)
                            if k not in stats_once:
                                stats_once[k] = {"n_hard": res["n_hard"], "occ_sum": res["occ_sum"]}
                        else:
                            gh, gw = int(g.shape[1]), int(g.shape[2])
                            toks = C.grid_to_tokens(g).to(torch.float32)
                            pooled, nh, osum = [], [], []
                            for ii in range(len(good)):
                                ck = (ii, gh, gw)
                                if ck not in wcache:
                                    wcache[ck] = C.material_object_weights(masks_list[ii], (gh, gw))
                                w, n_hard, occ_sum = wcache[ck]
                                pooled.append(C.material_pool_image(toks[ii], w))
                                nh.append(n_hard)
                                osum.append(occ_sum)
                            counts = [len(it["rows"]) for it in good]
                            vecs = {"meanpool": torch.cat(pooled)}
                            if p in glob:
                                gl = glob[p].to(torch.float32)
                                vecs["cls"] = torch.cat([gl[ii : ii + 1].expand(c, -1) for ii, c in enumerate(counts)])
                            else:
                                mn = toks.mean(dim=1)
                                vecs["mean"] = torch.cat([mn[ii : ii + 1].expand(c, -1) for ii, c in enumerate(counts)])
                            if k not in stats_once:
                                stats_once[k] = {"n_hard": torch.cat(nh), "occ_sum": torch.cat(osum)}
                        for rep, v in vecs.items():
                            sums[(k, rep)] = sums[(k, rep)] + v.to(torch.float32) if (k, rep) in sums else v.to(torch.float32).clone()
                if task == "mass136":
                    rows = np.asarray([it["rows"][0] for it in good], dtype=np.int64)
                    ok = np.ones(len(good), dtype=bool)
                else:
                    rows = np.asarray([r for it in good for r in it["rows"]], dtype=np.int64)
                    ok = np.asarray([o for it in good for o in it["ok"]], dtype=bool)
                local = np.asarray([local_of[int(r)] for r in rows], dtype=np.int64)
                for (k, rep), v in sums.items():
                    accs[k].put(rep, local, (v / float(len(seeds))).cpu().numpy())
                for k, st in stats_once.items():
                    nh = st["n_hard"].cpu().numpy().astype(np.int32)
                    accs[k].stats["n_hard"][local] = nh
                    accs[k].stats["occ_sum"][local] = st["occ_sum"].cpu().numpy().astype(np.float32)
                    if task == "mass136":
                        accs[k].stats["valid"][local] = True
                    else:
                        accs[k].stats["valid"][local] = C.material_valid(nh) & ok
            n_img += len(good)
            if args.progress_every and (bi + 1) % args.progress_every == 0:
                dt = time.time() - t0
                print(f"  [{spec.name}/{task}] batch {bi + 1}/{len(dl)}  {n_img} img  {n_img / max(dt, 1e-9):.2f} img/s", flush=True)
        elapsed = time.time() - t0
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        print(
            f"[00_extract] {spec.name}/{task} part {part}/{n_parts}: {n_img} img in {elapsed:.1f}s "
            f"({n_img / max(elapsed, 1e-9):.2f} img/s), peak {peak:.2f} GiB, load_errors={len(load_errors)}",
            flush=True,
        )
        info = {
            "part": part, "n_parts": n_parts, "n_rows": int(len(rows_in_part)), "n_images": int(n_img),
            "elapsed_s": round(elapsed, 2), "img_per_s": round(n_img / max(elapsed, 1e-9), 3),
            "peak_cuda_mem_gib": round(peak, 3), "batch_size": bs, "num_workers": args.num_workers,
            "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "host": platform.node(), "load_errors": load_errors, "grid_shapes": grid_shapes,
            "internal_k_average": internal_k,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for (p, s, k) in todo:
            C.write_part(C.part_path(out_root, task, spec.name, k, part, n_parts), accs[k].finish(rows_in_part), info)
        report.update(info)
        report.pop("load_errors", None)
        report["n_load_errors"] = len(load_errors)

    merged = []
    for (p, s, k) in keys:
        meta = dict(meta_common)
        meta.update(
            {
                "position": p,
                "sigma": s,
                "noise_k": spec.k_for(s),
                "noise_seeds": spec.seeds_for(s),
                "candidate_keys": spec.keys_for(task),
                "candidate_positions": list(spec.positions),
                "sigma_grid": spec.sigmas_for(task),
                "geometry": C.geometry_meta(spec, task),
                "smoke_limit": int(args.limit) if args.limit else None,
            }
        )
        m = C.merge_parts(out_root, task, spec.name, k, n_parts, table, meta, keep_parts=args.keep_parts)
        if m is not None:
            merged.append(k)
    report["merged_keys"] = merged
    report["done_keys"] = [k for (*_x, k) in keys if C.key_done(out_root, task, spec.name, k)]
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="registry model name, or module:spec_name (tests)")
    ap.add_argument("--task", nargs="+", required=True, choices=list(C.TASKS) + ["all"])
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N rows (mass) / instances (material)")
    ap.add_argument("--part", type=_parse_part, default=(0, 1), help="shard i/n (0-based), split by image groups")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=0, help="images per forward (default: spec)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-root", default=None, help="default features/v2_fair (or features/v2_fair_smoke with --limit)")
    ap.add_argument("--positions", nargs="*", default=None, help="subset of spec.positions to store (default: all)")
    ap.add_argument("--keep-parts", action="store_true")
    ap.add_argument("--progress-every", type=int, default=20)
    ap.add_argument("--report", default=None, help="write a JSON run report here")
    args = ap.parse_args()
    if args.num_workers > 4:
        raise SystemExit("COMMON_RULES: num_workers <= 4")
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        import tempfile

        tempfile.tempdir = "/dev/shm"
    if args.out_root is None:
        args.out_root = str(C.SMOKE_FEATURE_ROOT if args.limit else C.FEATURE_ROOT)
    tasks = list(C.TASKS) if "all" in args.task else args.task

    spec, mod = _resolve_model(args.model)
    meta_common = {
        "protocol_version": C.PROTOCOL_VERSION,
        "spec": spec.to_meta(),
        "precision": spec.precision,
        "weights_dir": spec.weights_dir,
        "env": os.environ.get("CONDA_DEFAULT_ENV", spec.env),
        "versions": _versions(),
        "code_sha256": _code_sha(mod),
        "command": " ".join(sys.argv),
        "pooling_rule_version": "v2_fair-1",
    }

    def _all_done(task):
        table_keys = [C.key_name(p, s) for s in spec.sigmas_for(task) for p in spec.positions if not args.positions or p in args.positions]
        part, n = args.part
        return all(
            C.key_done(args.out_root, task, spec.name, k)
            or Path(str(C.part_path(args.out_root, task, spec.name, k, part, n)) + ".done").exists()
            for k in table_keys
        )

    extractor = None
    reports = []
    allowed = list(spec.extra.get("tasks", C.TASKS)) if isinstance(spec.extra, dict) or hasattr(spec.extra, "get") else list(C.TASKS)
    skipped = [t for t in tasks if t not in allowed]
    if skipped:
        print(f"[00_extract] {spec.name}: spec.extra['tasks']={allowed} -> skip tasks {skipped}", flush=True)
    tasks = [t for t in tasks if t in allowed]
    for task in tasks:
        if extractor is None and not _all_done(task):
            t0 = time.time()
            extractor = mod.build(spec, args.device)
            print(f"[00_extract] built {spec.name} on {args.device} in {time.time() - t0:.1f}s", flush=True)
            desc = getattr(extractor, "describe", None)
            meta_common["backbone"] = desc() if callable(desc) else None
        reports.append(run_task(spec, mod, extractor, task, args, meta_common))
    if args.report:
        C.atomic_write_text(Path(args.report), json.dumps(reports, indent=1, default=str))
    print(json.dumps([{k: v for k, v in r.items() if k not in ("keys",)} for r in reports], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
