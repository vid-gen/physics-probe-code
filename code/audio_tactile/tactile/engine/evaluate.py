"""One evaluation unit = (config, split_seed, method): 5 folds -> all saved products (features are not saved here).

Protocol (unchanged, original code is called):
  P0       test sims: scripts/20_eval_p0.item_features + scripts/60.p0_sims;
           val sims : projection.pair_sims with W = I (float64), as scripts/25.
  P1*      projection.build_train_data / train_projection (TRAIN_SEED 0, device cuda) /
           pair_sims, W .pt with the scripts/60 metadata.
  test pairs  WORK/outputs/R1/pairs/<level>_seed<s>_fold<k>.parquet (04 rule; prep_r1.py)
  val pairs   WORK/outputs/R1/pairs_val/<level>_seed<s>_fold<k>.parquet (rng [s, k, 2])
  thresholds  scripts/25: per fold t_k = val-pair threshold maximising balanced accuracy
              (ties -> highest), applied to the fold's test pairs; rows fold /
              pooled_val_thresholds / mean_over_folds / median_val_threshold_on_oof /
              oof_eer_threshold / oof_youden_threshold.
  metrics     scripts/22.evaluate_config (OOF concat of the 5 folds; 5 subsets; best_threshold;
              per-fold point estimates) with the bootstrap replicates on the GPU
              (engine/gpu_metrics.py, aligned with the CPU code); retrieval = scripts/22
              retrieval_rows logic (seq level, numpy, unchanged).
Outputs in <out>/runs/<config>/seed<s>/<method>/:
  W_fold<k>.pt, curve_fold<k>.csv (P1 only)
  sims_test_<level>.parquet, sims_val_<level>.parquet  (pair columns + sim; 5 folds)
  pred_<level>.parquet  (a_id,b_id,label,sim,threshold,pred,fold,split_seed,level,+strata)
  boot_<level>.npz      (replicates per subset, materials, pairs_hash)
  rows_metrics.csv rows_subset.csv rows_per_fold.csv rows_retrieval.csv rows_threshold.csv
  rows_train.csv (P1)   DONE.json (last; existence = unit complete)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(WORK / "engine"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from touch_probe import metrics as M
from touch_probe import projection as P

import feat_transform as FT
import gpu_metrics as GM

R1 = WORK / "outputs" / "R1"
FOLDS = [0, 1, 2, 3, 4]
LEVELS = ["frame", "seq"]
TRAIN_SEED = 0
PAIR_COLS = ["a_id", "b_id", "label", "same_sensor", "same_category7", "fold"]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, WORK / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S20 = _load("eval_p0", "20_eval_p0.py")
S22 = _load("evaluate_sims", "22_evaluate_sims.py")
S25 = _load("threshold_analysis", "25_threshold_analysis.py")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_features(path: Path, n_rows: int) -> np.ndarray:
    f = np.load(path)
    if f.ndim != 2 or f.shape[0] != n_rows or f.dtype != np.float32 or not np.isfinite(f).all():
        raise ValueError(f"{path}: shape {f.shape} dtype {f.dtype} or non-finite")
    return f


def run_unit(cfg: dict, split_seed: int, method: str, out_root: Path,
             device: str = "cuda") -> Path:
    t_unit = time.time()
    odir = out_root / "runs" / cfg["config"] / f"seed{split_seed}" / method
    if (odir / "DONE.json").exists():
        print(f"skip {odir} (DONE)", flush=True)
        return odir
    odir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    index = pd.read_parquet(R1 / "features" / "index.parquet")
    split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{split_seed}.parquet")
    fpath = Path(cfg["feature_file"])
    feats = load_features(fpath, len(index))
    fsha = sha256(fpath)
    enc, pool = cfg["enc"], cfg["pool"]
    xf = cfg.get("feat_transform", "") or ""
    if xf not in FT.KINDS:
        raise ValueError(f"unknown feat_transform {xf!r}")
    base_cfg = {"method": method, "enc": enc, "pool": pool}
    tpairs = {(lv, k): pd.read_parquet(R1 / "pairs" / f"{lv}_seed{split_seed}_fold{k}.parquet")
              for lv in LEVELS for k in FOLDS}
    vpairs = {(lv, k): pd.read_parquet(R1 / "pairs_val" / f"{lv}_seed{split_seed}_fold{k}.parquet")
              for lv in LEVELS for k in FOLDS}
    p0_items = {lv: S20.item_features(feats, index, lv) for lv in LEVELS} \
        if method == "P0" and not xf else {}
    feats_by_fold: dict[int, np.ndarray] = {}
    weights: dict[int, torch.Tensor] = {}
    sims_t = {lv: [] for lv in LEVELS}
    sims_v = {lv: [] for lv in LEVELS}
    train_rows = []
    for k in FOLDS:
        roles = P.split_roles(split, k)
        t0 = time.time()
        fk = feats
        if xf:
            fk, xstate = FT.fit_apply(xf, feats, index, roles, device=device)
            feats_by_fold[k] = fk
            torch.save({**xstate, "config": cfg["config"], "split_seed": split_seed, "fold": k,
                        "features": str(fpath), "features_sha256": fsha},
                       odir / f"xform_fold{k}.pt")
            if method == "P0":
                p0_items = {lv: S20.item_features(fk, index, lv) for lv in LEVELS}
        if method == "P0":
            w = torch.eye(fk.shape[1], dtype=torch.float64)
        else:
            data = P.build_train_data(fk, index, manifest, roles, split_seed, k)
            assert not data.used_materials & set(roles["test"]), "training touched test materials"
            res = P.train_projection(data, method, TRAIN_SEED, split_seed, k, device=device)
            w = res.weight
            torch.save({
                "weight": res.weight, "method": method, "encoder": enc, "pool": pool,
                "config": cfg["config"], "split_seed": split_seed, "train_seed": TRAIN_SEED,
                "fold": k, "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
                "n_batches_per_epoch": res.n_batches_per_epoch,
                "hyper": {"proj_dim": P.PROJ_DIM, "tau": P.TAU, "margin": P.MARGIN,
                          "lr": P.LR, "weight_decay": P.WEIGHT_DECAY,
                          "max_epochs": P.MAX_EPOCHS, "n_mat": P.N_MAT_PER_BATCH,
                          "n_seq": P.N_SEQ_PER_MAT, "input_l2norm": True},
                "features": str(fpath), "features_sha256": fsha,
                "train_materials": roles["train"], "val_materials": roles["val"],
                **({"feat_transform": xf, "feat_transform_file": f"xform_fold{k}.pt"}
                   if xf else {}),
            }, odir / f"W_fold{k}.pt")
            res.curve.to_csv(odir / f"curve_fold{k}.csv", index=False)
            train_rows.append({
                "method": method, "encoder": enc, "pool": pool, "config": cfg["config"],
                "features": fpath.name, "feat_dim": fk.shape[1], "split_seed": split_seed,
                "fold": k, "train_seed": TRAIN_SEED, "n_train_materials": len(roles["train"]),
                "n_val_materials": len(roles["val"]), "n_train_seqs": data.n_train_seqs,
                "n_train_frames": len(data.feats_train),
                "n_batches_per_epoch": res.n_batches_per_epoch,
                "n_val_pairs": len(data.val_labels), "n_val_pos": int(data.val_labels.sum()),
                "val_auroc_epoch0": float(res.curve.val_auroc.iloc[0]),
                "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
                "last_val_auroc": float(res.curve.val_auroc.iloc[-1]),
                "train_seconds": round(time.time() - t0, 2)})
        weights[k] = w
        for lv in LEVELS:
            pr = tpairs[(lv, k)]
            mats = set(pr.a_id.str.split("/").str[0]) | set(pr.b_id.str.split("/").str[0])
            assert mats <= set(roles["test"])
            if method == "P0":
                x, lut = p0_items[lv]
                ia = np.fromiter((lut[a] for a in pr.a_id), dtype=np.int64, count=len(pr))
                ib = np.fromiter((lut[b] for b in pr.b_id), dtype=np.int64, count=len(pr))
                st = pr.copy()
                st["sim"] = np.einsum("ij,ij->i", x[ia], x[ib]).astype(np.float32)
            else:
                st = P.pair_sims(w, fk, index, pr, lv)
            assert len(st) == len(pr)
            sims_t[lv].append(st)
            vp = vpairs[(lv, k)]
            vm = set(vp.a_id.str.split("/").str[0]) | set(vp.b_id.str.split("/").str[0])
            assert vm <= set(roles["val"]) and not vm & set(roles["test"])
            sims_v[lv].append(P.pair_sims(w, fk, index, vp, lv))
    if train_rows:
        atomic_csv(pd.DataFrame(train_rows), odir / "rows_train.csv")

    met_rows, sub_rows, pf_rows, thr_rows, ret_rows = [], [], [], [], []
    extra = {"split_seed": split_seed, "config": cfg["config"]}
    boot_info = {}
    for lv in LEVELS:
        df = pd.concat(sims_t[lv], ignore_index=True)
        dv = pd.concat(sims_v[lv], ignore_index=True)
        atomic_parquet(df, odir / f"sims_test_{lv}.parquet")
        atomic_parquet(dv, odir / f"sims_val_{lv}.parquet")
        uni = M.PairUniverse(df.a_id.to_numpy(), df.b_id.to_numpy(), df.label.to_numpy())
        sim = df.sim.to_numpy().astype(np.float64)
        lab_all = df.label.to_numpy()
        cfg_k = {**base_cfg, "level": lv, "seed": split_seed}
        reps_store = {}
        for sub in S22.SUBSETS:
            mask = S22.subset_mask(df, sub)
            point, reps = GM.bootstrap_metrics_gpu(uni, sim, mask, device=device)
            pt = np.array([point[m] for m in M.METRIC_NAMES])
            reps_store[f"point_{sub}"] = pt
            reps_store[f"reps_{sub}"] = reps
            lab = lab_all[mask] == 1
            nn = (int(mask.sum()), int(lab.sum()), int((~lab).sum()))
            if sub == "all":
                met_rows.append({**cfg_k, "status": "ok", "n_pairs": nn[0], "n_pos": nn[1],
                                 "n_neg": nn[2], "n_materials": len(uni.materials),
                                 "n_boot": int(uni.n_boot), **S22.ci_cols(pt, reps),
                                 "best_threshold": float(M.best_threshold(sim, lab_all)),
                                 "r1_pairs_check": "match", **extra})
            else:
                sub_rows.append({**cfg_k, "subset": sub, "n_pairs": nn[0], "n_pos": nn[1],
                                 "n_neg": nn[2], **S22.ci_cols(pt, reps), **extra})
        for k in FOLDS:
            m = df.fold.to_numpy() == k
            r = M.pair_metrics(sim[m], lab_all[m])
            pf_rows.append({**cfg_k, "fold": k, **{x: r[x] for x in M.METRIC_NAMES},
                            "n_pairs": int(m.sum()), "n_pos": int(lab_all[m].sum()), **extra})
        np.savez(odir / f".boot_{lv}.tmp.npz", materials=uni.materials.astype(str),
                 pairs_hash=np.array(S22.pairs_hash(df)), metric_names=np.array(M.METRIC_NAMES),
                 **reps_store)
        os.replace(odir / f".boot_{lv}.tmp.npz", odir / f"boot_{lv}.npz")
        boot_info[lv] = list(uni.materials)
        base = {"method": method, "enc": enc, "pool": pool, "level": lv, "seed": split_seed}
        pred = np.zeros(len(df), dtype=bool)
        thr_col = np.zeros(len(df), dtype=np.float64)
        ts, per_fold = [], []
        for k in FOLDS:
            vk = dv[dv.fold.to_numpy() == k]
            vs = vk.sim.to_numpy().astype(np.float64)
            vy = vk.label.to_numpy()
            v_auc = float(roc_auc_score(vy, vs))
            t_k = S25.best_balacc_threshold(vs, vy)
            v_r = S25.rates(vs, vy, t_k)
            m = df.fold.to_numpy() == k
            sk, yk = sim[m], lab_all[m]
            t_r = S25.rates(sk, yk, t_k)
            pred[m] = sk >= t_k
            thr_col[m] = t_k
            _, tpr_o, fpr_o = S25.sweep(sk, yk)
            ts.append(t_k)
            per_fold.append(t_r)
            thr_rows.append({**base, "row_type": "fold", "fold": k, "threshold": t_k,
                             "selected_on": f"val materials fold {k} (domain-external)",
                             "n_val_pairs": len(vk), "n_val_pos": int(vy.sum()),
                             "val_auroc": v_auc, "val_bal_acc": v_r["bal_acc"],
                             "n_test_pairs": int(m.sum()), "n_test_pos": int(yk.sum()),
                             "test_auroc": float(roc_auc_score(yk, sk)),
                             **{f"test_{x}": t_r[x] for x in ("tpr", "fpr", "bal_acc", "acc")},
                             "test_oracle_bal_acc": float(0.5 * (1 + np.max(tpr_o - fpr_o))),
                             **extra})
        lab = lab_all.astype(bool)
        pooled = {"tpr": float(pred[lab].mean()), "fpr": float(pred[~lab].mean()),
                  "acc": float((pred == lab).mean())}
        pooled["bal_acc"] = 0.5 * (pooled["tpr"] + 1.0 - pooled["fpr"])
        ci = S25.bootstrap_rates(df, pred)
        common = {"n_test_pairs": len(df), "n_test_pos": int(lab.sum()),
                  "test_auroc": float(roc_auc_score(lab_all, sim))}
        thr_rows.append({**base, "row_type": "pooled_val_thresholds", "fold": "all",
                         "threshold": float(np.median(ts)),
                         "selected_on": "per-fold val thresholds t_k (threshold col = median)",
                         **common, **{f"test_{x}": pooled[x] for x in pooled},
                         **{f"test_{x}_ci_low": ci[x][0] for x in ci},
                         **{f"test_{x}_ci_high": ci[x][1] for x in ci},
                         "threshold_min": float(np.min(ts)), "threshold_max": float(np.max(ts)),
                         **extra})
        pfd = pd.DataFrame(per_fold)
        thr_rows.append({**base, "row_type": "mean_over_folds", "fold": "mean",
                         "threshold": float(np.mean(ts)), "threshold_sd": float(np.std(ts, ddof=1)),
                         "selected_on": "per-fold val thresholds (mean +- sd over 5 folds)",
                         **{f"test_{x}": float(pfd[x].mean()) for x in pfd},
                         **{f"test_{x}_sd": float(pfd[x].std(ddof=1)) for x in pfd}, **extra})
        t_med = float(np.median(ts))
        for rt, t, note in (
                ("median_val_threshold_on_oof", t_med,
                 "median of the 5 val thresholds applied to all OOF pairs"),
                ("oof_eer_threshold", S25.eer_threshold(sim, lab_all),
                 "chosen on OOF test pairs (optimistic)"),
                ("oof_youden_threshold", S25.best_balacc_threshold(sim, lab_all),
                 "chosen on OOF test pairs (optimistic; = max balanced accuracy)")):
            r = S25.rates(sim, lab_all, t)
            ci_t = S25.bootstrap_rates(df, sim >= t)
            thr_rows.append({**base, "row_type": rt, "fold": "all", "threshold": t,
                             "selected_on": note, **common, **{f"test_{x}": r[x] for x in r},
                             **{f"test_{x}_ci_low": ci_t[x][0] for x in ci_t},
                             **{f"test_{x}_ci_high": ci_t[x][1] for x in ci_t}, **extra})
        pr_df = pd.DataFrame({"a_id": df.a_id, "b_id": df.b_id, "label": df.label,
                              "sim": df.sim, "threshold": thr_col.astype(np.float32),
                              "pred": pred.astype(np.int8), "fold": df.fold,
                              "split_seed": np.int8(split_seed), "level": lv,
                              "same_sensor": df.same_sensor, "same_category7": df.same_category7})
        atomic_parquet(pr_df, odir / f"pred_{lv}.parquet")
        if lv == "seq":
            ret_rows.append({**{k: v for k, v in base.items() if k != "level"},
                             **retrieval(method, feats, index, split, weights,
                                         np.asarray(uni.materials), fpath,
                                         feats_by_fold or None), **extra})
    atomic_csv(pd.DataFrame(met_rows), odir / "rows_metrics.csv")
    atomic_csv(pd.DataFrame(sub_rows), odir / "rows_subset.csv")
    atomic_csv(pd.DataFrame(pf_rows), odir / "rows_per_fold.csv")
    atomic_csv(pd.DataFrame(thr_rows), odir / "rows_threshold.csv")
    atomic_csv(pd.DataFrame(ret_rows), odir / "rows_retrieval.csv")
    done = {"config": cfg["config"], "enc": enc, "pool": pool, "method": method,
            "split_seed": split_seed, "features": str(fpath), "features_sha256": fsha,
            "seconds": round(time.time() - t_unit, 1), "device": torch.cuda.get_device_name(0),
            "host": os.uname().nodename, "torch": torch.__version__,
            "time": time.strftime("%F %T"),
            **({"feat_transform": xf} if xf else {}),
            "files": sorted(p.name for p in odir.iterdir() if not p.name.startswith("."))}
    (odir / ".DONE.tmp").write_text(json.dumps(done, indent=1))
    os.replace(odir / ".DONE.tmp", odir / "DONE.json")
    print(f"unit done {odir} {done['seconds']}s", flush=True)
    return odir


def retrieval(method, feats, index, split, weights, materials_list, fpath,
              feats_by_fold=None) -> dict:
    """scripts/22 retrieval_rows with in-memory features / W (same arithmetic).
    feats_by_fold (per-fold feature transform): queries of test fold k use fold k's features."""
    counts = M.boot_counts(len(materials_list))
    x, lut = S20.item_features(feats, index, "seq")
    ids = np.array(sorted(lut), dtype=object)
    mats = M.material_of(ids)
    test = split[split.role == "test"].set_index("material_id").fold
    groups = test.loc[mats].to_numpy()
    xs = x[[lut[i] for i in ids]]
    if feats_by_fold:
        xs = None
        for k in FOLDS:
            xk, lutk = S20.item_features(feats_by_fold[k], index, "seq")
            xk = xk[[lutk[i] for i in ids]]
            if xs is None:
                xs = np.zeros_like(xk)
            xs[groups == k] = xk[groups == k]
    if method == "P0":
        emb = xs
        src = f"features {fpath}"
    else:
        emb = np.zeros((len(ids), 128))
        for k in FOLDS:
            w = weights[k].detach().cpu().double().numpy()
            m = groups == k
            emb[m] = xs[m].astype(np.float32).astype(np.float64) @ w.T
        src = f"W_fold*.pt; feats {fpath}"
    sens = np.array([i.split("/")[2] for i in ids])
    hits, nn = M.retrieval_top1(emb, mats, groups, return_nn=True)
    reps = M.bootstrap_rate(hits, mats, materials_list, counts)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    hits_x = M.retrieval_top1(emb, mats, groups, sensors=sens, cross_sensor=True)
    reps_x = M.bootstrap_rate(hits_x, mats, materials_list, counts)
    lo_x, hi_x = np.nanpercentile(reps_x, [2.5, 97.5])
    per_fold = {f"top1_fold{k}": float(hits[groups == k].mean()) for k in FOLDS}
    return {"status": "ok", "source": src, "n_queries": len(ids), "top1": float(hits.mean()),
            "top1_ci_low": float(lo), "top1_ci_high": float(hi),
            "chance": M.retrieval_chance(mats, groups),
            "nn_same_sensor_frac": float(np.mean(sens[nn] == sens)),
            "top1_cross_sensor_gallery": float(hits_x.mean()),
            "top1_cross_sensor_ci_low": float(lo_x), "top1_cross_sensor_ci_high": float(hi_x),
            **per_fold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, nargs="+", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--method", required=True, choices=["P0", "P1supcon", "P1pair"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import grid
    cfg = grid.load_tables(a.table).set_index("config").loc[a.config].to_dict()
    cfg["config"] = a.config
    run_unit(cfg, a.seed, a.method, a.out)


if __name__ == "__main__":
    main()
