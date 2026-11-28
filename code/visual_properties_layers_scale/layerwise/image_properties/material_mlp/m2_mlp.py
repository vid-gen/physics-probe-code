#!/usr/bin/env python
"""Material last-layer MLP readout (R4 = 2-layer MLP + SupCon + cosine), v2 pair set / v2 drop set / three splits.

Head and training protocol are used unchanged from the earlier pipeline (git HEAD) ``mass_probe.material_pair.proj_head.fit_proj_head`` (R4, see
configs/hypotheses_material_pair_mlp_head.yaml and scripts/58_material_pair_mlp_head.py); grid and selection rule are also the same as script 58:
  h in {256, 1024} x p in {0, 0.3} x wd in {1e-4, 1e-2}, seeds {0,1,2};
  average the val cosine over the 3 seeds of each combination -> highest val AUROC (ties: smaller h, larger p, larger wd);
  threshold = select_threshold(val_y, 3-seed mean val score); test score = 3-seed mean cosine of that combination, scored once.
Differences from the earlier script 58 (v2 port): features = last-layer meanpool of the unified v2 pipeline; pairs / drop set / R3 training instances = v2 context
(material_invalid_union_v2.json; naflex-256 additionally removes its own invalid instances); R4 training instances = v2 r3_rows (drop set already removed);
preprocessing = row L2 -> StandardScaler (fit on training instances only; computed here with torch fp64 on GPU, equivalent to sklearn ddof=0, zero variance set to 1).

usage:
  python m2_mlp.py worker --wid 0      # scheduling loop: take (model, dataset, split) units whose feature check passed, in ORDER; mkdir lock, skip if it exists
  python m2_mlp.py unit --model m --ds abo --split S1
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib
from mlib import MT

from mass_probe.material_pair import proj_head as PH
import batched_head as BH
from mass_probe.material_pair.readout_gpu import l2_normalize_t

SEEDS = (0, 1, 2)
H_GRID = (256, 1024)
P_GRID = (0.0, 0.3)
WD_GRID = (1e-4, 1e-2)
OUT = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise/results/paco_material"
LOCKS = mlib.M / "locks"


def grid() -> List[Dict[str, Any]]:
    return [{"head": "R4", "h": h, "p": p, "wd": wd} for h, p, wd in itertools.product(H_GRID, P_GRID, WD_GRID)]


def combo_tag(cfg) -> str:
    return f"h{int(cfg['h'])}_p{float(cfg['p']):.1f}_wd{cfg['wd']:.0e}"


def tie_key(cfg):
    return (float(cfg.get("h") or 0), -float(cfg.get("p") or 0.0), -float(cfg["wd"]))


def select_combo(aucs, cfgs) -> int:
    a = np.where(np.isfinite(np.asarray(aucs, np.float64)), np.asarray(aucs, np.float64), -np.inf)
    tied = [i for i in range(len(cfgs)) if a[i] >= a.max() - 1e-12]
    return min(tied, key=lambda i: tie_key(cfgs[i]))


def preprocess(F: np.ndarray, train_rows: np.ndarray, dev: str = "cuda") -> np.ndarray:
    """Row L2 -> StandardScaler (fit on training instances; ddof=0; zero variance scale=1, as sklearn) -> float32."""
    Ft = torch.as_tensor(np.nan_to_num(F, nan=0.0), dtype=torch.float64, device=dev)
    Xn = l2_normalize_t(Ft)
    tr = Xn[torch.as_tensor(train_rows, device=dev)]
    mean = tr.mean(dim=0)
    var = ((tr - mean) ** 2).mean(dim=0)
    scale = torch.sqrt(var)
    eps = 10 * torch.finfo(torch.float64).eps
    scale = torch.where(scale < eps * torch.clamp(mean.abs(), min=1.0), torch.ones_like(scale), scale)
    X = ((Xn - mean) / scale).to(torch.float32).cpu().numpy()
    del Ft, Xn, tr
    return X


def unit_dir(ds, model, split, key=None) -> Path:
    assert ds == "paco", ds
    return OUT / model / "mlp" / (key or "last") / split


def run_unit(model: str, ds: str, split: str, emit=print, key=None) -> None:
    d = unit_dir(ds, model, split, key)
    if (d / "DONE").is_file():
        emit(f"[M2] {ds}/{model}/{split} already done, skipping")
        return
    t0 = time.time()
    ctx, F, key, info = mlib.model_context(ds, model, key)
    sd = ctx.splits[split]
    fold = int(split.split("f")[1]) if split.startswith("S2") else -1
    rows_used = ctx.rows_in_use()
    if not np.all(np.isfinite(F[rows_used])):
        raise ValueError(f"{ds}/{model}: features of used instances contain nan/inf")
    X = preprocess(F, sd.r3_rows)
    Xtr, mats = X[sd.r3_rows], np.asarray(sd.r3_mats)
    uv, inv = np.unique(np.concatenate([sd.val.ia, sd.val.ib]), return_inverse=True)
    Xv, via, vib = X[uv], inv[: sd.val.ia.size], inv[sd.val.ia.size:]
    t_ia = np.concatenate([t.ia for t in sd.tests])
    t_ib = np.concatenate([t.ib for t in sd.tests])
    meta = {"ds": ds, "model": model, "key": key, "split": split, "n_train": int(sd.r3_rows.size),
            "n_val": int(sd.val.y.size), "n_test": int(t_ia.size),
            "val_sum": int(sd.val.ia.sum() + 3 * sd.val.ib.sum()), "test_sum": int(t_ia.sum() + 3 * t_ib.sum()),
            "union_sha256": info["union_sha256"], "pair_set_differs": info["pair_set_differs"]}
    fits = d / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    cfgs = grid()
    runs: Dict[Any, Dict[str, Any]] = {}
    def load_cached(ci, s):
        p = fits / f"{combo_tag(cfgs[ci])}_s{s}.npz"
        if not p.is_file():
            return None
        z = np.load(p, allow_pickle=False)
        cm = json.loads(str(z["meta"]))
        for k, v in meta.items():
            if cm.get(k) != v:
                raise RuntimeError(f"cache {p} meta mismatch {k}: {cm.get(k)} != {v}")
        return {"s_val": z["s_val"], "s_test": z["s_test"], "diag": json.loads(str(z["diag"]))}

    for h in H_GRID:
        mem = [(ci, s) for ci, cfg in enumerate(cfgs) if int(cfg["h"]) == h for s in SEEDS]
        todo = []
        for ci, s in mem:
            r = load_cached(ci, s)
            if r is None:
                todo.append((ci, s))
            else:
                runs[(ci, s)] = r
        if not todo:
            continue
        res = BH.fit_group(Xtr, mats, Xv, via, vib, sd.val.y,
                           [{"h": h, "p": cfgs[ci]["p"], "wd": cfgs[ci]["wd"], "seed": s} for ci, s in todo])
        for (ci, s), r in zip(todo, res):
            s_val = BH.score_pairs(r["params"], Xv, via, vib)
            s_test = BH.score_pairs(r["params"], X, t_ia, t_ib)
            diag = r["diag"]
            torch.save(BH.to_state_dict(r["params"]), fits / f"{combo_tag(cfgs[ci])}_s{s}.pt")
            tmp = fits / f"{combo_tag(cfgs[ci])}_s{s}.tmp.npz"
            np.savez(tmp, s_val=s_val, s_test=s_test, meta=json.dumps(meta), diag=json.dumps(diag))
            os.replace(tmp, fits / f"{combo_tag(cfgs[ci])}_s{s}.npz")
            runs[(ci, s)] = {"s_val": s_val, "s_test": s_test, "diag": diag}
        emit(f"    fit {ds}/{model}/{split} h={h}: {len(todo)} members {res[0]['diag']['group_time_s']:.0f}s; "
             + " ".join(f"{combo_tag(cfgs[ci])}/s{s}:{runs[(ci, s)]['diag']['best_step']}/"
                        f"{runs[(ci, s)]['diag']['best_val_auroc']:.3f}" for ci, s in todo))
        del res
    vy = sd.val.y
    mean_val = [np.mean([runs[(ci, s)]["s_val"] for s in SEEDS], axis=0) for ci in range(len(cfgs))]
    mean_test = [np.mean([runs[(ci, s)]["s_test"] for s in SEEDS], axis=0) for ci in range(len(cfgs))]
    aucs = [MT.auroc(vy, v) for v in mean_val]
    sel = select_combo(aucs, cfgs)
    thr, vb = MT.select_threshold(vy, mean_val[sel])
    s_test = mean_test[sel]
    mets, preds = [], []
    off = 0
    for tg in sd.tests:
        n = tg.ia.size
        s = s_test[off: off + n]
        off += n
        pred = (np.asarray(s, np.float64) >= thr).astype(int)
        full = tg.kind in MT.FULL_METRIC_KINDS
        mm = MT.pair_metrics(tg.y, s, pred, full)
        n_img = int(np.unique(np.concatenate([tg.meta["image_id_a"].to_numpy(), tg.meta["image_id_b"].to_numpy()])).size)
        mets.append({"model": model, "key": key, "split_name": split, "fold": fold, "test_kind": tg.kind,
                     "group": tg.group, "readout": "R4", "C": np.nan, "threshold": thr, "n_pairs": int(n),
                     "n_images": n_img, "n_dropped": sd.n_dropped, **mm, "val_bacc": vb, "val_auroc": aucs[sel],
                     "combo": combo_tag(cfgs[sel])})
        if tg.group == "all":
            pp = tg.meta.copy()
            pp["label"], pp["score"], pp["pred"] = tg.y, np.asarray(s, np.float64), pred
            pp["test_kind"], pp["split_name"], pp["fold"], pp["readout"] = tg.kind, split, fold, "R4"
            pp["model"], pp["key"] = model, key
            preds.append(pp)
    hp = []
    for ci, cfg in enumerate(cfgs):
        for s in SEEDS:
            dg = runs[(ci, s)]["diag"]
            hp.append({"ds": ds, "model": model, "key": key, "split_name": split, "combo": combo_tag(cfg),
                       "h": cfg["h"], "p": cfg["p"], "wd": cfg["wd"], "seed": s,
                       "val_auroc_seed": MT.auroc(vy, runs[(ci, s)]["s_val"]), "val_auroc_3seed": aucs[ci],
                       "selected": ci == sel, "best_step": dg["best_step"], "stop_step": dg["stop_step"],
                       "early_stopped": dg["early_stopped"], "val_auroc_init": dg.get("val_auroc_init"),
                       "train_time_s": dg["train_time_s"], "n_train": dg["n_train"],
                       "n_train_classes": dg["n_train_classes"], "threshold": thr if ci == sel else np.nan,
                       "val_bacc_selected": vb if ci == sel else np.nan})
    wdir = d / "weights"
    wdir.mkdir(exist_ok=True)
    for s in SEEDS:
        src = fits / f"{combo_tag(cfgs[sel])}_s{s}.pt"
        if src.is_file():
            shutil.copy2(src, wdir / src.name)
    pd.DataFrame(mets).to_csv(d / "metrics.csv", index=False)
    pd.DataFrame(hp).to_csv(d / "hyperparams.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(d / "predictions.parquet", index=False)
    mlib.atomic_write(d / "unit.json", json.dumps({**meta, **info, "selected_combo": combo_tag(cfgs[sel]),
                                                   "selected_cfg": cfgs[sel], "threshold": thr, "val_bacc": vb,
                                                   "val_auroc": aucs[sel], "seconds": round(time.time() - t0, 1),
                                                   "head_protocol": "proj_head.fit_proj_head R4 (git HEAD 151f3ff)",
                                                   "weights": "weights/<combo>_s{0,1,2}.pt = state_dicts of the selected combination, 3 seeds"},
                                                  indent=1, default=float, ensure_ascii=False))
    for pt in fits.glob("*.pt"):
        pt.unlink()
    (d / "DONE").write_text(time.strftime("%F %T"))
    emit(f"[M2] {ds}/{model}/{split}: selected {combo_tag(cfgs[sel])} val_auc={aucs[sel]:.4f} "
         + " ".join(f"{m['test_kind']}/{m['group']}={m['bacc']:.4f}" for m in mets if m["group"] == "all")
         + f"  {time.time() - t0:.0f}s")


def units():
    return [(m, ds, sp) for m in mlib.ORDER for ds in mlib.DATASETS for sp in mlib.SPLITS]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def claim(u) -> bool:
    LOCKS.mkdir(parents=True, exist_ok=True)
    lk = LOCKS / ("__".join(u) + ".lock")
    try:
        lk.mkdir()
    except FileExistsError:
        try:
            h, pid = (lk / "owner").read_text().split()
            if h == mlib.host() and not _pid_alive(int(pid)):
                shutil.rmtree(lk, ignore_errors=True)
                lk.mkdir()
            else:
                return False
        except (FileNotFoundError, ValueError, FileExistsError):
            return False
    (lk / "owner").write_text(f"{mlib.host()} {os.getpid()}")
    return True


def release(u) -> None:
    shutil.rmtree(LOCKS / ("__".join(u) + ".lock"), ignore_errors=True)


def worker(wid: int) -> int:
    torch.set_num_threads(2)

    def emit(msg):
        print(f"[{time.strftime('%H:%M:%S')}] [w{wid}] {msg}", flush=True)

    emit("worker started")
    while True:
        if (mlib.M / "M_FAILED").is_file():
            emit("found M_FAILED, exiting")
            return 1
        pending, ran = 0, False
        for u in units():
            m, ds, sp = u
            d = unit_dir(ds, m, sp)
            if (d / "DONE").is_file() or (d / "FAILED").is_file():
                continue
            pending += 1
            if not (mlib.M / "m1" / f"{m}.PASS").is_file():
                continue
            if not claim(u):
                continue
            try:
                run_unit(m, ds, sp, emit)
            except Exception:
                tb = traceback.format_exc()
                emit(f"unit {u} failed:\n{tb}")
                d.mkdir(parents=True, exist_ok=True)
                (d / "FAILED").write_text(tb)
            finally:
                release(u)
                torch.cuda.empty_cache()
            ran = True
            break
        if pending == 0:
            emit("all units finished, exiting")
            return 0
        if not ran:
            if (mlib.M / "EXTRACT_ALL_DONE").is_file():
                free = [u for u in units() if not (unit_dir(u[1], u[0], u[2]) / "DONE").is_file()
                        and not (unit_dir(u[1], u[0], u[2]) / "FAILED").is_file()
                        and not (LOCKS / ("__".join(u) + ".lock")).exists()]
                if not free:
                    emit("remaining units are held by other workers, exiting")
                    return 0
            time.sleep(20)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--wid", type=int, default=0)
    u = sub.add_parser("unit")
    u.add_argument("--model", required=True)
    u.add_argument("--ds", required=True)
    u.add_argument("--split", required=True)
    u.add_argument("--key", default=None)
    us = sub.add_parser("units", help="all 6 splits x given keys for one (model, ds), sequential (queue task)")
    us.add_argument("--model", required=True)
    us.add_argument("--ds", required=True)
    us.add_argument("--keys", required=True, help="comma list of store keys, e.g. L06,L12,L18,L24")
    a = ap.parse_args()
    if a.cmd == "units":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        bad = 0
        for k in a.keys.split(","):
            for sp in mlib.SPLITS:
                try:
                    run_unit(a.model, a.ds, sp, key=k)
                except Exception:
                    bad += 1
                    d = unit_dir(a.ds, a.model, sp, k)
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "FAILED").write_text(traceback.format_exc())
                    print(traceback.format_exc(), flush=True)
                torch.cuda.empty_cache()
        return 1 if bad else 0
    if a.cmd == "worker":
        return worker(a.wid)
    run_unit(a.model, a.ds, a.split, key=a.key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
