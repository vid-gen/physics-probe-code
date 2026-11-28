#!/usr/bin/env python
"""ri_distance_probe.py -- RealImpact probe pipeline, step 4.1: four-bin distance probe (distance_mm).

Data
  manifest : data/manifest_realimpact_full.csv (20400 rows = 34 objects x 600; row order aligned with emb / clips)
  emb      : <emb_dir>/emb_{beats,beats_rand}_{raw,norm}.npy  (N, 13, 2, 768) fp16; axis 1 = layer 0..12, axis 2 = [mean, onset]
             <emb_dir>/emb_logmel_{raw,norm}.npy               (N, D)            -> layer=0, pool="na"
  clips    : <clips_dir>/clips_{raw,norm}.npy                  (N, 32000) fp32   -> one-dimensional RMS(dB) baseline
  subsets  : mic7 = mic==7 (40 clips per object); allmic = all 600 clips
  labels   : distance_mm in {0,333,666,1000} -> classes 0..3

Splits (independent of subset / version / encoder; all experiments share one split file)
  stratum = material_v2 if in_material_exp==1 else "Unknown" (the 6 low-confidence objects form their own stratum).
  5 object folds: inside every stratum shuffle with RandomState(split_seed); strata are concatenated in sorted order and the
  i-th object goes to fold i % 5.
  Validation objects: for every (fold, seed) round(0.25 * n_train) training objects are drawn stratified (largest-remainder
            allocation, RandomState(1000 * seed + fold)). Validation is only used to choose C / MLP early stopping; every
            test fold is evaluated once.

Probes
  linear : multinomial logistic regression, objective mean CE + ||W||^2 / (2 C M) (intercept not penalised), GPU batched L-BFGS
           (src/probe_multi/lbfgs_batched.fit_softmax_lbfgs, fp64, tol 1e-9, max_iter 20000).
           Features are z-scored with training-row statistics. C in C_GRID is chosen on inner-train (= train - val) -> val
           (highest validation accuracy, ties -> smaller C), then refitted with the chosen C on all training objects
           (inner-train + val) and evaluated once on the test fold.
  mlp    : D -> 256 -> ReLU -> 4, Adam lr 1e-3, batch 256, at most 200 epochs, early stopping on validation accuracy with
           patience 10; the weights of the best validation epoch are evaluated on the test fold (trained on inner-train only;
           z-score with inner-train statistics). Only run on the best linear layer (chosen per (encoder,version,subset,pool)
           by mean linear validation accuracy).
  rms    : one-dimensional feature = per-clip RMS(dB) = 20 log10(sqrt(mean(x^2)) + 1e-12), x = encoder input clips_{version}.npy,
           same linear pipeline (encoder="rms", pool="na", layer=0).

Significance (permutation test)
  configuration = (encoder,pool,layer,probe in {linear,mlp}) with the highest mean validation accuracy under norm / mic7
  (default --perm_select val). Statistic = mean test accuracy over the 5 folds for seed=seeds[0] (folds weighted equally).
  Null distribution: distance labels shuffled inside every object (only within the rows of the current subset, train and test
          together); every permutation re-runs the 5-fold train/test.
          default --perm_mode full: the complete pipeline is re-run (linear: C re-selected on validation and refitted;
          MLP: early stopping on validation), identical to the observed pipeline;
          --perm_mode fixed: linear uses the observed per-fold C / MLP the observed per-fold best epoch (approximation, control only).
  p = (1 + #{null >= observed}) / (1 + n_perm).

Outputs (--out_dir, default outputs/ri_probe/distance/)
  results.csv       columns encoder,version,subset,pool,layer,probe,fold,seed,acc,macro_f1 + helper columns
  confusion/*.npy   one (n_folds,4,4) int array per (encoder,version,subset,pool,layer,probe,seed) (rows = true, columns = predicted)
  confusion_all.npy (len(results), 4, 4), aligned with the rows of results.csv (written by the summary stage)
  summary_by_layer.csv / summary.csv / perm_test.json / perm_null.npy / splits.json / split_check.csv

Usage
  synthetic smoke test: python src/ri_distance_probe.py --fake --stage all --n_perm 1000
  real data           : see code/audio_tactile/RUN_COMMANDS.md
"""
import os
import sys
import csv
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(HERE, "probe_multi")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import lbfgs_batched as LB

DIST_CLASSES = [0, 333, 666, 1000]
N_CLASS = 4
C_GRID = [0.01, 0.1, 1.0, 10.0]
POOLS = ["mean", "onset"]
SUBSETS = ["mic7", "allmic"]
VERSIONS = ["raw", "norm"]
ENCODERS = ["beats", "beats_rand", "logmel"]
LBFGS_TOL = 1e-9
LBFGS_MAX_ITER = 20000
MLP_HIDDEN = 256
MLP_LR = 1e-3
MLP_BS = 256
MLP_MAX_EPOCHS = 200
MLP_PATIENCE = 10
VAL_FRAC = 0.25
RESULT_COLS = ["encoder", "version", "subset", "pool", "layer", "probe", "fold", "seed", "acc", "macro_f1",
               "val_acc", "C", "epochs", "n_train", "n_val", "n_test", "converged", "gnorm", "n_iter"]
KEY_COLS = ["encoder", "version", "subset", "pool", "layer", "probe", "seed"]

DEFAULT_MANIFEST = os.path.join(ROOT, "data", "manifest_realimpact_full.csv")
DEFAULT_EMB_DIR = os.path.join(ROOT, "outputs", "ri")
DEFAULT_OUT_DIR = os.path.join(ROOT, "outputs", "ri_probe", "distance")
FAKE_DIR = os.path.join(ROOT, "outputs", "ri_probe", "fake_dist")


def log(msg, fh=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def load_manifest(path):
    df = pd.read_csv(path)
    need = ["clip_id", "name", "material_v2", "in_material_exp", "distance_mm", "mic", "angle"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"manifest {path} is missing columns {miss}")
    bad = set(df["distance_mm"].unique()) - set(DIST_CLASSES)
    if bad:
        raise ValueError(f"unexpected distance_mm values {bad}")
    df = df.reset_index(drop=True)
    df["stratum"] = np.where(df["in_material_exp"].astype(int) == 1, df["material_v2"].astype(str), "Unknown")
    df["y"] = df["distance_mm"].map({d: i for i, d in enumerate(DIST_CLASSES)}).astype(int)
    return df


def object_strata(df):
    """name -> stratum (unique per object)."""
    g = df.groupby("name")["stratum"].agg(lambda s: sorted(set(s)))
    for n, v in g.items():
        if len(v) != 1:
            raise ValueError(f"stratum of object {n} is not unique {v}")
    return {n: v[0] for n, v in g.items()}


def make_object_folds(strata, n_folds=5, split_seed=0):
    """Stratified object-level K folds. Returns list[list[name]] (test objects of every fold)."""
    rs = np.random.RandomState(split_seed)
    order = []
    for st in sorted(set(strata.values())):
        objs = sorted([n for n, s in strata.items() if s == st])
        objs = [objs[i] for i in rs.permutation(len(objs))]
        order.extend(objs)
    folds = [[] for _ in range(n_folds)]
    for i, n in enumerate(order):
        folds[i % n_folds].append(n)
    return [sorted(f) for f in folds]


def make_val_objects(train_objs, strata, frac=VAL_FRAC, seed=0):
    """Draw round(frac * n) stratified validation objects from the training objects (largest-remainder allocation)."""
    train_objs = sorted(train_objs)
    n_val = int(round(frac * len(train_objs)))
    by = {}
    for n in train_objs:
        by.setdefault(strata[n], []).append(n)
    keys = sorted(by)
    exact = np.array([frac * len(by[k]) for k in keys])
    quota = np.floor(exact).astype(int)
    rem = n_val - quota.sum()
    if rem > 0:
        frac_part = exact - quota
        for i in sorted(range(len(keys)), key=lambda i: (-frac_part[i], keys[i]))[:rem]:
            quota[i] += 1
    rs = np.random.RandomState(seed)
    val = []
    for k, q in zip(keys, quota):
        objs = by[k]
        pick = rs.permutation(len(objs))[:q]
        val.extend(objs[i] for i in pick)
    return sorted(val)


def build_splits(df, n_folds=5, split_seed=0, seeds=(0,)):
    strata = object_strata(df)
    folds = make_object_folds(strata, n_folds, split_seed)
    all_objs = sorted(strata)
    splits = []
    for f, test in enumerate(folds):
        train = sorted(set(all_objs) - set(test))
        for s in seeds:
            val = make_val_objects(train, strata, VAL_FRAC, seed=1000 * s + f)
            splits.append(dict(fold=f, seed=int(s), test=test, val=val,
                               inner=sorted(set(train) - set(val)), train=train))
    return splits, strata


def subset_mask(df, subset):
    if subset == "mic7":
        return (df["mic"].values == 7)
    if subset == "allmic":
        return np.ones(len(df), dtype=bool)
    raise ValueError(subset)


def rows_of(df, mask, objs):
    return np.where(mask & df["name"].isin(objs).values)[0]


def check_splits(df, splits, strata, subsets=SUBSETS):
    """Folds disjoint / val subset of train / every test fold has 4 classes / strata balanced. Returns (records, all_ok)."""
    recs = []
    ok_all = True
    n_folds = max(s["fold"] for s in splits) + 1
    tests = {s["fold"]: set(s["test"]) for s in splits}
    union = set().union(*tests.values())
    pair_inter = max(len(tests[a] & tests[b]) for a in range(n_folds) for b in range(n_folds) if a != b)
    cover_ok = (union == set(strata)) and sum(len(t) for t in tests.values()) == len(strata)
    for sp in splits:
        te, va, inn, tr = map(set, (sp["test"], sp["val"], sp["inner"], sp["train"]))
        r = dict(fold=sp["fold"], seed=sp["seed"], n_test_obj=len(te), n_val_obj=len(va), n_inner_obj=len(inn),
                 test_train_inter=len(te & tr), val_test_inter=len(va & te), val_inner_inter=len(va & inn),
                 val_subset_of_train=int(va <= tr), inner_plus_val_eq_train=int((inn | va) == tr),
                 max_pairwise_test_fold_inter=pair_inter, folds_cover_all_once=int(cover_ok),
                 test_strata=json.dumps({k: sum(strata[n] == k for n in te) for k in sorted(set(strata.values()))}))
        for sub in subsets:
            m = subset_mask(df, sub)
            for part, objs in (("test", te), ("val", va), ("inner", inn)):
                rr = rows_of(df, m, objs)
                cls = np.bincount(df["y"].values[rr], minlength=N_CLASS)
                r[f"{sub}_{part}_rows"] = int(len(rr))
                r[f"{sub}_{part}_classes"] = int((cls > 0).sum())
        ok = (r["test_train_inter"] == 0 and r["val_test_inter"] == 0 and r["val_inner_inter"] == 0
              and r["val_subset_of_train"] == 1 and r["inner_plus_val_eq_train"] == 1 and pair_inter == 0
              and cover_ok and all(r[f"{sub}_test_classes"] == N_CLASS for sub in subsets))
        r["ok"] = int(ok)
        ok_all &= ok
        recs.append(r)
    for st in sorted(set(strata.values())):
        cnt = [sum(strata[n] == st for n in tests[f]) for f in range(n_folds)]
        if max(cnt) - min(cnt) > 1:
            ok_all = False
    return recs, bool(ok_all)


def rms_db(x):
    x = np.asarray(x, dtype=np.float64)
    return 20.0 * np.log10(np.sqrt(np.mean(x * x, axis=-1)) + 1e-12)


def compute_rms_db_file(clips_path, chunk=512):
    X = np.load(clips_path, mmap_mode="r")
    out = np.empty(X.shape[0], dtype=np.float64)
    for i in range(0, X.shape[0], chunk):
        out[i:i + chunk] = rms_db(X[i:i + chunk])
    return out


def get_rms_feature(version, clips_dir, cache_dir, n_rows):
    cache = os.path.join(cache_dir, f"rms_db_{version}.npy")
    if os.path.exists(cache):
        r = np.load(cache)
    else:
        r = compute_rms_db_file(os.path.join(clips_dir, f"clips_{version}.npy"))
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache, r)
    if r.shape[0] != n_rows:
        raise ValueError(f"RMS rows {r.shape[0]} != manifest {n_rows}")
    if not np.all(np.isfinite(r)):
        raise ValueError("RMS feature contains non-finite values")
    return r[:, None]


class EmbStore:
    """Load emb files lazily (mmap); returns one layer / pool as (N, D) float64."""

    def __init__(self, emb_dir, n_rows):
        self.emb_dir, self.n_rows, self._cache = emb_dir, n_rows, {}

    def arr(self, encoder, version):
        k = (encoder, version)
        if k not in self._cache:
            self._cache.clear()
            a = np.load(os.path.join(self.emb_dir, f"emb_{encoder}_{version}.npy"), mmap_mode="r")
            if a.shape[0] != self.n_rows:
                raise ValueError(f"emb_{encoder}_{version} rows {a.shape[0]} != manifest {self.n_rows}")
            self._cache[k] = a
        return self._cache[k]

    def configs(self, encoder, version, pools=POOLS, layers=None):
        a = self.arr(encoder, version)
        if a.ndim == 2:
            return [("na", 0)]
        L = list(range(a.shape[1])) if layers is None else [li for li in layers if li < a.shape[1]]
        return [(p, li) for p in pools for li in L]

    def get(self, encoder, version, pool, layer):
        a = self.arr(encoder, version)
        if a.ndim == 2:
            X = np.asarray(a, dtype=np.float64)
        else:
            X = np.asarray(a[:, layer, POOLS.index(pool), :], dtype=np.float64)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{encoder}/{version}/{pool}/L{layer} contains non-finite values")
        return X


def confusion(y, p, K=N_CLASS):
    return np.bincount(np.asarray(y) * K + np.asarray(p), minlength=K * K).reshape(K, K)


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    prec_den = cm.sum(0)
    rec_den = cm.sum(1)
    f1 = np.zeros(len(tp))
    for k in range(len(tp)):
        den = prec_den[k] + rec_den[k]
        f1[k] = 2 * tp[k] / den if den > 0 else 0.0
    return float(f1.mean())


def _standardize(Xtr, *others):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def _std_stats(Xtr):
    """Same mean / std as _standardize (std < 1e-6 replaced by 1); used when saving readout heads."""
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def fit_softmax_many(problems, device, tol=LBFGS_TOL, max_iter=LBFGS_MAX_ITER, budget_gb=6.0):
    """problems: list of (Xtr[M,D] standardised, ytr[M], C). Batched fits in chunks that fit the GPU memory budget. Returns list of (W[K,D], b[K], info)."""
    import torch
    out = [None] * len(problems)
    D = problems[0][0].shape[1]
    order = list(range(len(problems)))
    i = 0
    while i < len(order):
        j = i
        Mmax = 0
        while j < len(order):
            M_new = max(Mmax, problems[order[j]][0].shape[0])
            G_new = j - i + 1
            gb = G_new * M_new * (D + 8 * N_CLASS) * 8 / 1e9
            if gb > budget_gb and j > i:
                break
            Mmax, j = M_new, j + 1
        idx = order[i:j]
        G = len(idx)
        X = torch.zeros(G, Mmax, D, dtype=torch.float64, device=device)
        y = torch.zeros(G, Mmax, dtype=torch.long, device=device)
        Mg, Cs = [], []
        for g, k in enumerate(idx):
            Xk, yk, Ck = problems[k]
            X[g, :len(yk)] = torch.as_tensor(Xk, dtype=torch.float64, device=device)
            y[g, :len(yk)] = torch.as_tensor(yk, dtype=torch.long, device=device)
            Mg.append(len(yk))
            Cs.append(Ck)
        W, b, infos = LB.fit_softmax_lbfgs(X, y, N_CLASS, Cs, Mg, max_iter=max_iter, tol=tol)
        W, b = W.cpu().numpy(), b.cpu().numpy()
        for g, k in enumerate(idx):
            out[k] = (W[g], b[g], infos[g])
        del X, y
        i = j
    return out


def _predict(W, b, X):
    return np.argmax(X @ W.T + b, axis=1)


def run_linear_cv_multi(X, ys, fold_rows, device, C_grid=C_GRID, fixed_C=None, budget_gb=6.0, keep=False):
    """X [N,D] float64; ys: list of label vectors [N] (several label sets at once for the permutation test).
    fold_rows: list of dict(inner, val, train, test) row-index arrays.
    fixed_C=None: for every label set and fold, C is chosen from C_grid on inner-train -> val (highest val acc, ties -> smaller C),
    then refitted on train (inner-train + val) and tested; fixed_C=list (per fold) skips the C selection.
    Returns list (per label set) of list (per fold) of dict(C, val_acc, pred, ...)."""
    n_f, n_y = len(fold_rows), len(ys)
    if fixed_C is None:
        stdv = [_standardize(X[fr["inner"]], X[fr["val"]]) for fr in fold_rows]
        probs, meta = [], []
        for j, y in enumerate(ys):
            for f, fr in enumerate(fold_rows):
                for C in C_grid:
                    probs.append((stdv[f][0], y[fr["inner"]], C))
                    meta.append((j, f, C))
        fits = fit_softmax_many(probs, device, budget_gb=budget_gb)
        best = {}
        for (j, f, C), (W, b, info) in zip(meta, fits):
            va = float(np.mean(_predict(W, b, stdv[f][1]) == ys[j][fold_rows[f]["val"]]))
            if (j, f) not in best or va > best[(j, f)][1]:
                best[(j, f)] = (C, va)
        Cs = [[best[(j, f)][0] for f in range(n_f)] for j in range(n_y)]
        vas = [[best[(j, f)][1] for f in range(n_f)] for j in range(n_y)]
    else:
        Cs = [list(fixed_C) for _ in range(n_y)]
        vas = [[float("nan")] * n_f for _ in range(n_y)]
    stdt = [_standardize(X[fr["train"]], X[fr["test"]]) for fr in fold_rows]
    probs, meta = [], []
    for j, y in enumerate(ys):
        for f, fr in enumerate(fold_rows):
            probs.append((stdt[f][0], y[fr["train"]], Cs[j][f]))
            meta.append((j, f))
    fits = fit_softmax_many(probs, device, budget_gb=budget_gb)
    out = [[None] * n_f for _ in range(n_y)]
    for (j, f), (W, b, info) in zip(meta, fits):
        out[j][f] = dict(C=Cs[j][f], val_acc=vas[j][f], pred=_predict(W, b, stdt[f][1]), n_iter=info["n_iter"],
                         gnorm=info["gnorm"], converged=info["converged"], epochs=-1)
        if keep:
            mu, sd = _std_stats(X[fold_rows[f]["train"]])
            out[j][f].update(W=W, b=b, mu=mu, sd=sd, logits=stdt[f][1] @ W.T + b)
    return out


def run_linear_cv(X, y, fold_rows, device, C_grid=C_GRID, fixed_C=None, budget_gb=6.0, keep=False):
    """Single label set: returns per fold dict(C, val_acc, pred, n_iter, gnorm, converged)."""
    return run_linear_cv_multi(X, [y], fold_rows, device, C_grid, fixed_C, budget_gb, keep=keep)[0]


def train_mlp_batched(problems, device, seed=0, hidden=MLP_HIDDEN, lr=MLP_LR, bs=MLP_BS,
                      max_epochs=MLP_MAX_EPOCHS, patience=MLP_PATIENCE, fixed_epochs=None, keep=False):
    """problems: list of dict(Xtr, ytr, Xva, yva, Xte) (all standardised, float).
    Early stopping: the snapshot is updated only on a strict improvement of val acc; a problem stops after patience epochs
    without improvement. fixed_epochs: list[int] (epochs per problem, validation ignored; used by the permutation test).
    Returns list of dict(pred_test, val_acc, best_epoch, stop_epoch)."""
    import torch
    G = len(problems)
    D = problems[0]["Xtr"].shape[1]
    dt = torch.float32

    def pad(key, dtype):
        M = max(p[key].shape[0] for p in problems)
        shape = (G, M) + tuple(problems[0][key].shape[1:])
        T = torch.zeros(shape, dtype=dtype, device=device)
        for g, p in enumerate(problems):
            T[g, :p[key].shape[0]] = torch.as_tensor(np.asarray(p[key]), dtype=dtype, device=device)
        n = torch.as_tensor([p[key].shape[0] for p in problems], device=device)
        return T, n

    Xtr, ntr = pad("Xtr", dt)
    ytr, _ = pad("ytr", torch.long)
    Xte, nte = pad("Xte", dt)
    has_val = fixed_epochs is None
    if has_val:
        Xva, nva = pad("Xva", dt)
        yva, _ = pad("yva", torch.long)
        mva = (torch.arange(Xva.shape[1], device=device)[None] < nva[:, None]).to(dt)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    b1_ = 1.0 / np.sqrt(D)
    b2_ = 1.0 / np.sqrt(hidden)
    W1 = ((torch.rand(G, D, hidden, generator=gen) * 2 - 1) * b1_).to(device).requires_grad_()
    c1 = ((torch.rand(G, hidden, generator=gen) * 2 - 1) * b1_).to(device).requires_grad_()
    W2 = ((torch.rand(G, hidden, N_CLASS, generator=gen) * 2 - 1) * b2_).to(device).requires_grad_()
    c2 = ((torch.rand(G, N_CLASS, generator=gen) * 2 - 1) * b2_).to(device).requires_grad_()
    params = [W1, c1, W2, c2]
    opt = torch.optim.Adam(params, lr=lr)
    snap = [p.detach().clone() for p in params]

    def fwd(X, ps=None):
        A1, a1, A2, a2 = ps if ps is not None else params
        h = torch.relu(torch.bmm(X, A1) + a1[:, None])
        return torch.bmm(h, A2) + a2[:, None]

    Mtr = Xtr.shape[1]
    steps = int(np.ceil(Mtr / bs))
    best_acc = torch.full((G,), -1.0, device=device)
    best_ep = torch.zeros(G, dtype=torch.long, device=device)
    bad = torch.zeros(G, dtype=torch.long, device=device)
    active = torch.ones(G, dtype=torch.bool, device=device)
    target = None if has_val else torch.as_tensor(fixed_epochs, device=device)
    n_ep = max_epochs if has_val else int(max(fixed_epochs))
    stop_ep = torch.full((G,), n_ep, dtype=torch.long, device=device)
    gidx = torch.arange(G, device=device)[:, None]
    for ep in range(1, n_ep + 1):
        keys = torch.rand(G, Mtr, generator=gen).to(device)
        keys[torch.arange(Mtr, device=device)[None] >= ntr[:, None]] = 2.0
        perm = keys.argsort(1)
        for s in range(steps):
            pos = s * bs + torch.arange(bs, device=device)[None].expand(G, -1)
            valid = (pos < ntr[:, None]) & active[:, None]
            if not bool(valid.any()):
                continue
            idx = perm.gather(1, pos.clamp(max=Mtr - 1))
            xb = Xtr[gidx, idx]
            yb = ytr[gidx, idx]
            logits = fwd(xb)
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, N_CLASS), yb.reshape(-1),
                                                   reduction="none").view(G, bs)
            w = valid.to(dt)
            loss = ((ce * w).sum(1) / w.sum(1).clamp(min=1.0)).sum()
            opt.zero_grad(set_to_none=False)
            loss.backward()
            freeze = ~(valid.any(1))
            before = [p.detach().clone() for p in params] if bool(freeze.any()) else None
            opt.step()
            if before is not None:
                with torch.no_grad():
                    for p, q in zip(params, before):
                        fm = freeze.view((-1,) + (1,) * (p.dim() - 1))
                        p.copy_(torch.where(fm, q, p))
        with torch.no_grad():
            if has_val:
                pv = fwd(Xva).argmax(2)
                acc = ((pv == yva).to(dt) * mva).sum(1) / nva.to(dt)
                imp = active & (acc > best_acc)
                best_acc = torch.where(imp, acc, best_acc)
                best_ep = torch.where(imp, torch.full_like(best_ep, ep), best_ep)
                bad = torch.where(imp, torch.zeros_like(bad), bad + active.long())
                for p, q in zip(params, snap):
                    fm = imp.view((-1,) + (1,) * (p.dim() - 1))
                    q.copy_(torch.where(fm, p, q))
                newly = active & (bad >= patience)
                stop_ep = torch.where(newly, torch.full_like(stop_ep, ep), stop_ep)
                active = active & ~newly
            else:
                hit = target == ep
                for p, q in zip(params, snap):
                    fm = hit.view((-1,) + (1,) * (p.dim() - 1))
                    q.copy_(torch.where(fm, p, q))
                active = active & (target > ep)
            if not bool(active.any()):
                break
    with torch.no_grad():
        lt = fwd(Xte, snap)
        pt = lt.argmax(2).cpu().numpy()
        if keep:
            lt = lt.cpu().numpy()
            snap_np = [q.detach().cpu().numpy() for q in snap]
    out = []
    for g, p in enumerate(problems):
        out.append(dict(pred=pt[g, :p["Xte"].shape[0]],
                        val_acc=float(best_acc[g]) if has_val else float("nan"),
                        best_epoch=int(best_ep[g]) if has_val else int(fixed_epochs[g]),
                        stop_epoch=int(stop_ep[g])))
        if keep:
            out[-1].update(W1=snap_np[0][g], c1=snap_np[1][g], W2=snap_np[2][g], c2=snap_np[3][g],
                           logits=lt[g, :p["Xte"].shape[0]])
    return out


def run_mlp_cv_multi(X, ys, fold_rows, device, seed=0, fixed_epochs=None, keep=False, **kw):
    """Batched MLP over several label sets. fixed_epochs=None: early stopping on val acc; otherwise list (per fold) of fixed
    epoch counts, validation ignored. Folds of one label set share the initialisation random stream (seed);
    returns list (per label set) of list (per fold)."""
    std = [_standardize(X[fr["inner"]], X[fr["val"]], X[fr["test"]]) for fr in fold_rows]
    probs, meta = [], []
    for j, y in enumerate(ys):
        for f, fr in enumerate(fold_rows):
            probs.append(dict(Xtr=std[f][0], ytr=y[fr["inner"]], Xva=std[f][1], yva=y[fr["val"]], Xte=std[f][2]))
            meta.append((j, f))
    fe = None if fixed_epochs is None else [fixed_epochs[f] for (_, f) in meta]
    outs = train_mlp_batched(probs, device, seed=seed, fixed_epochs=fe, keep=keep, **kw)
    res = [[None] * len(fold_rows) for _ in ys]
    for (j, f), o in zip(meta, outs):
        res[j][f] = dict(C=float("nan"), val_acc=o["val_acc"], pred=o["pred"], n_iter=-1, gnorm=float("nan"),
                         converged=True, epochs=o["best_epoch"])
        if keep:
            mu, sd = _std_stats(X[fold_rows[f]["inner"]])
            res[j][f].update(mu=mu, sd=sd, logits=o["logits"], W1=o["W1"], c1=o["c1"], W2=o["W2"], c2=o["c2"],
                             stop_epoch=o["stop_epoch"])
    return res


def run_mlp_cv(X, y, fold_rows, device, seed=0, fixed_epochs=None, keep=False, **kw):
    return run_mlp_cv_multi(X, [y], fold_rows, device, seed=seed, fixed_epochs=fixed_epochs, keep=keep, **kw)[0]


def permute_within_object(y, obj_codes, rng, rows=None):
    """Shuffle labels inside every object (class counts per object preserved). If rows is given, only those rows
    (the current subset) are shuffled; other labels are unchanged."""
    yp = y.copy()
    rows = np.arange(len(y)) if rows is None else np.asarray(rows)
    oc = obj_codes[rows]
    for o in np.unique(oc):
        idx = rows[oc == o]
        yp[idx] = y[idx[rng.permutation(len(idx))]]
    return yp


def perm_p_value(observed, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def permutation_test(X, y, obj_codes, fold_rows, probe, device, n_perm=1000, perm_seed=12345, mode="full",
                     fixed_C=None, fixed_epochs=None, seed=0, batch=50, budget_gb=6.0, fh=None, perm_rows=None):
    """Null distribution: the whole pipeline is re-run after every permutation; statistic = mean test acc over folds (equal weights).
    mode="full"  : identical to the observed pipeline (linear: C chosen on validation + refit; MLP: validation early stopping), exact test;
    mode="fixed" : linear uses the per-fold C (fixed_C) / MLP the per-fold epoch count (fixed_epochs), faster approximation."""
    rng = np.random.RandomState(perm_seed)
    null = np.empty(n_perm)
    t0 = time.time()
    b0 = 0
    while b0 < n_perm:
        B = min(batch, n_perm - b0)
        ys = [permute_within_object(y, obj_codes, rng, perm_rows) for _ in range(B)]
        if probe == "linear":
            res = run_linear_cv_multi(X, ys, fold_rows, device, fixed_C=None if mode == "full" else fixed_C,
                                      budget_gb=budget_gb)
        elif probe == "mlp":
            res = run_mlp_cv_multi(X, ys, fold_rows, device, seed=seed + 7919 * (b0 + 1),
                                   fixed_epochs=None if mode == "full" else fixed_epochs)
        else:
            raise ValueError(probe)
        for j in range(B):
            null[b0 + j] = np.mean([np.mean(res[j][f]["pred"] == ys[j][fr["test"]])
                                    for f, fr in enumerate(fold_rows)])
        b0 += B
        log(f"  perm {b0}/{n_perm}  null_mean={null[:b0].mean():.4f}  dt={time.time()-t0:.0f}s", fh)
    return null


FAKE_STRATA = [("Ceramic", 1, 14), ("Metal", 1, 8), ("Plastic", 1, 4), ("Glass", 1, 2),
               ("Glass", 0, 4), ("Polycarbonate", 0, 2)]


def make_fake_manifest():
    rows = []
    oid = 0
    for mat, inm, n in FAKE_STRATA:
        for _ in range(n):
            oid += 1
            name = f"{oid}_Fake{mat}{'' if inm else 'LowConf'}"
            h = 0
            for d in DIST_CLASSES:
                for a in range(0, 181, 20):
                    for m in range(15):
                        rows.append(dict(clip_id=f"{name}__a{a:03d}_d{d}_m{m:02d}", name=name, material_v2=mat,
                                         in_material_exp=inm, hit0_row=h, angle=a, distance_mm=d, mic=m))
                        h += 1
    return pd.DataFrame(rows)


def synth_clips_1overr(df, n_samp=1600, sr=16000, obj_spread_db=1.0, noise_rel=1e-3, seed=0):
    """Synthetic 1/r level data: damped sine with amplitude A_obj * 0.23 / r, r = sqrt((0.23 + d/1000)^2 + z_mic^2),
    z_mic = -0.91 + 0.13 * mic (RealImpact rig geometry); A_obj in dB uniform within +-obj_spread_db."""
    rs = np.random.RandomState(seed)
    names = sorted(df["name"].unique())
    A = {n: 10 ** (rs.uniform(-obj_spread_db, obj_spread_db) / 20) for n in names}
    F = {n: rs.uniform(300, 3000) for n in names}
    t = np.arange(n_samp) / sr
    horiz = 0.23 + df["distance_mm"].values / 1000.0
    z = -0.91 + 0.13 * df["mic"].values
    r = np.sqrt(horiz ** 2 + z ** 2)
    X = np.empty((len(df), n_samp), dtype=np.float32)
    env = np.exp(-t / 0.03)
    for i, (n, ri) in enumerate(zip(df["name"].values, r)):
        amp = A[n] * 0.23 / ri
        X[i] = amp * env * np.sin(2 * np.pi * F[n] * t + rs.uniform(0, 2 * np.pi)) \
            + noise_rel * rs.randn(n_samp)
    raw = (X * (0.95 / np.abs(X).max())).astype(np.float32)
    norm = (X * (0.95 / np.abs(X).max(1, keepdims=True))).astype(np.float32)
    return raw, norm


def make_fake(fake_dir, n_layers=2, dim=64, logmel_dim=32, signal=0.35, seed=0):
    """Random data of the same layout (fewer layers / dims). The last beats layer carries a distance one-hot signal in its
    first 4 dims (other layers pure noise); beats_rand / logmel are pure noise."""
    os.makedirs(fake_dir, exist_ok=True)
    df = make_fake_manifest()
    rs = np.random.RandomState(seed)
    raw, norm = synth_clips_1overr(df, seed=seed)
    df["peak_raw"] = np.abs(raw).max(1)
    df["rms_raw_db"] = rms_db(raw)
    df.to_csv(os.path.join(fake_dir, "manifest_fake.csv"), index=False)
    np.save(os.path.join(fake_dir, "clips_raw.npy"), raw)
    np.save(os.path.join(fake_dir, "clips_norm.npy"), norm)
    y = df["distance_mm"].map({d: i for i, d in enumerate(DIST_CLASSES)}).values
    onehot = np.eye(N_CLASS)[y]
    for enc in ["beats", "beats_rand"]:
        for ver in VERSIONS:
            E = rs.randn(len(df), n_layers, 2, dim).astype(np.float32)
            if enc == "beats":
                E[:, n_layers - 1, :, :N_CLASS] += signal * onehot[:, None, :]
            np.save(os.path.join(fake_dir, f"emb_{enc}_{ver}.npy"), E.astype(np.float16))
    for ver in VERSIONS:
        np.save(os.path.join(fake_dir, f"emb_logmel_{ver}.npy"), rs.randn(len(df), logmel_dim).astype(np.float16))
    meta = dict(n_rows=len(df), n_layers=n_layers, dim=dim, logmel_dim=logmel_dim, signal=signal, seed=seed,
                signal_layer=n_layers - 1, clips_len=raw.shape[1])
    json.dump(meta, open(os.path.join(fake_dir, "fake_meta.json"), "w"), indent=2)
    return df


def fold_rows_for(df, splits, mask, seed):
    frs = []
    for sp in [s for s in splits if s["seed"] == seed]:
        frs.append(dict(fold=sp["fold"], inner=rows_of(df, mask, sp["inner"]), val=rows_of(df, mask, sp["val"]),
                        train=rows_of(df, mask, sp["train"]), test=rows_of(df, mask, sp["test"])))
    return sorted(frs, key=lambda r: r["fold"])


def done_keys(results_csv):
    if not os.path.exists(results_csv):
        return set()
    d = pd.read_csv(results_csv)
    return set(tuple(str(v) for v in r) for r in d[KEY_COLS].itertuples(index=False))


def key_of(enc, ver, sub, pool, layer, probe, seed):
    return tuple(str(v) for v in (enc, ver, sub, pool, layer, probe, seed))


def write_results(out_dir, enc, ver, sub, pool, layer, probe, seed, y, fold_rows, res):
    path = os.path.join(out_dir, "results.csv")
    cms = []
    rows = []
    for fr, r in zip(fold_rows, res):
        yt = y[fr["test"]]
        cm = confusion(yt, r["pred"])
        cms.append(cm)
        rows.append(dict(encoder=enc, version=ver, subset=sub, pool=pool, layer=layer, probe=probe, fold=fr["fold"],
                         seed=seed, acc=round(float(np.mean(r["pred"] == yt)), 6), macro_f1=round(macro_f1(cm), 6),
                         val_acc=round(float(r["val_acc"]), 6), C=r["C"], epochs=r["epochs"],
                         n_train=len(fr["inner"]) if probe == "mlp" else len(fr["train"]), n_val=len(fr["val"]),
                         n_test=len(fr["test"]), converged=bool(r["converged"]), gnorm=r["gnorm"], n_iter=r["n_iter"]))
    cdir = os.path.join(out_dir, "confusion")
    os.makedirs(cdir, exist_ok=True)
    np.save(os.path.join(cdir, f"{enc}_{ver}_{sub}_{pool}_L{layer}_{probe}_s{seed}.npy"), np.stack(cms))
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    return rows


HEAD_INDEX_COLS = ["file", "encoder", "version", "subset", "pool", "layer", "layer_real", "probe", "fold", "seed",
                   "acc", "macro_f1", "val_acc", "C", "epochs", "n_train", "n_test", "results_csv"]
PROB_INDEX_COLS = ["file", "encoder", "version", "subset", "pool", "layer", "layer_real", "probe", "seed",
                   "n_folds", "n_rows", "acc_mean", "results_csv"]


def real_layer(emb_dir, enc, layer):
    """Stored layer -> real layer (via emb_<enc>_layer_map.json when present, identity otherwise)."""
    f = os.path.join(emb_dir, f"emb_{enc}_layer_map.json")
    if enc in ("rms", "logmel") or not os.path.exists(f):
        return int(layer)
    return int(json.load(open(f))[str(int(layer))])


def _append_index(path, cols, rows):
    """Append to index.csv under a file lock (safe when several processes share the directory)."""
    import fcntl
    import io
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=cols)
            if f.tell() == 0 and os.path.getsize(path) == 0:
                w.writeheader()
            for r in rows:
                w.writerow(r)
            f.write(buf.getvalue())
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def save_heads_probs(args, enc, ver, sub, pool, layer, probe, seed, y, fold_rows, res):
    """Called before write_results (a row in results.csv implies head and probabilities are on disk; a resumed run overwrites files of the same name)."""
    import torch
    lr_ = real_layer(args.emb_dir, enc, layer)
    stem = f"{enc}_{ver}_{sub}_{pool}_L{lr_}_{probe}_s{seed}"
    res_csv = os.path.abspath(os.path.join(args.out_dir, "results.csv"))
    feat = dict(emb_file=("clips_%s.npy -> rms_db" % ver) if enc == "rms" else f"emb_{enc}_{ver}.npy",
                pool=pool, layer_stored=int(layer), layer_real=lr_, subset=sub,
                standardize="(x - mean) / std, std = population std (ddof=0); std < 1e-6 is replaced by 1")
    hrows, P, R, Yv, Fv = [], [], [], [], []
    for fr, r in zip(fold_rows, res):
        yt = y[fr["test"]]
        cm = confusion(yt, r["pred"])
        acc = round(float(np.mean(r["pred"] == yt)), 6)
        n_tr = len(fr["inner"]) if probe == "mlp" else len(fr["train"])
        meta = dict(encoder=enc, version=ver, subset=sub, pool=pool, layer=int(layer), layer_real=lr_, probe=probe,
                    fold=int(fr["fold"]), seed=int(seed), acc=acc, macro_f1=round(macro_f1(cm), 6),
                    val_acc=round(float(r["val_acc"]), 6), C=r["C"], epochs=r["epochs"], n_train=n_tr,
                    n_test=len(fr["test"]))
        if args.save_heads:
            d = dict(meta=meta, feature=feat, classes_distance_mm=DIST_CLASSES,
                     feat_mean=np.asarray(r["mu"], np.float64), feat_std=np.asarray(r["sd"], np.float64),
                     feat_var=np.asarray(r["sd"], np.float64) ** 2,
                     test_rows=np.asarray(fr["test"], np.int32), results_csv=res_csv)
            if probe == "linear":
                d.update(kind="linear_softmax", coef=np.asarray(r["W"], np.float64),
                         intercept=np.asarray(r["b"], np.float64), C=float(r["C"]),
                         C_grid=list(C_GRID), fit_rows="train(=inner+val)",
                         objective="mean CE + ||W||^2/(2 C M); intercept not penalized; L-BFGS fp64",
                         predict="logits = ((x - feat_mean) / feat_std) @ coef.T + intercept")
            else:
                D = int(np.asarray(r["W1"]).shape[0])
                d.update(kind="mlp", state_dict={
                    "0.weight": torch.as_tensor(np.ascontiguousarray(np.asarray(r["W1"]).T)),
                    "0.bias": torch.as_tensor(np.asarray(r["c1"])),
                    "2.weight": torch.as_tensor(np.ascontiguousarray(np.asarray(r["W2"]).T)),
                    "2.bias": torch.as_tensor(np.asarray(r["c2"]))},
                    arch=dict(layout="nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_class))",
                              in_dim=D, hidden=MLP_HIDDEN, n_class=N_CLASS, dtype="float32"),
                    train=dict(optimizer="Adam", lr=MLP_LR, batch_size=MLP_BS, max_epochs=MLP_MAX_EPOCHS,
                               patience=MLP_PATIENCE, init_seed=int(seed), best_epoch=int(r["epochs"]),
                               stop_epoch=int(r.get("stop_epoch", -1)), fit_rows="inner(=train-val)",
                               early_stop="snapshot updated only on a strict val acc improvement"),
                    predict="logits = relu(xs @ 0.weight.T + 0.bias) @ 2.weight.T + 2.bias, xs = (x - feat_mean) / feat_std")
            fn = f"{stem}_f{int(fr['fold'])}.pt"
            os.makedirs(args.save_heads, exist_ok=True)
            tmp = os.path.join(args.save_heads, fn + ".tmp")
            torch.save(d, tmp)
            os.replace(tmp, os.path.join(args.save_heads, fn))
            hrows.append(dict(file=fn, **{k: meta[k] for k in HEAD_INDEX_COLS if k in meta}, results_csv=res_csv))
        P.append(_softmax(r["logits"]).astype(np.float16))
        R.append(np.asarray(fr["test"], np.int32))
        Yv.append(yt.astype(np.int8))
        Fv.append(np.full(len(yt), int(fr["fold"]), np.int8))
    if args.save_heads:
        _append_index(os.path.join(args.save_heads, "index.csv"), HEAD_INDEX_COLS, hrows)
    if args.save_probs:
        os.makedirs(args.save_probs, exist_ok=True)
        fn = stem + ".npz"
        tmp = os.path.join(args.save_probs, stem + ".tmp.npz")
        np.savez(tmp, probs=np.concatenate(P), row=np.concatenate(R), y=np.concatenate(Yv),
                 fold=np.concatenate(Fv), seed=np.full(sum(len(r_) for r_ in R), int(seed), np.int16),
                 classes_distance_mm=np.asarray(DIST_CLASSES, np.int16))
        os.replace(tmp, os.path.join(args.save_probs, fn))
        accs = [float(np.mean(r["pred"] == y[fr["test"]])) for fr, r in zip(fold_rows, res)]
        _append_index(os.path.join(args.save_probs, "index.csv"), PROB_INDEX_COLS,
                      [dict(file=fn, encoder=enc, version=ver, subset=sub, pool=pool, layer=int(layer), layer_real=lr_,
                            probe=probe, seed=int(seed), n_folds=len(fold_rows), n_rows=int(sum(len(r_) for r_ in R)),
                            acc_mean=round(float(np.mean(accs)), 6), results_csv=res_csv)])


def stage_linear(args, df, splits, store, fh):
    import torch
    done = done_keys(os.path.join(args.out_dir, "results.csv"))
    y = df["y"].values
    for ver in args.versions:
        for sub in args.subsets:
            mask = subset_mask(df, sub)
            for seed in args.seeds:
                frs = fold_rows_for(df, splits, mask, seed)
                if "rms" in args.probes and key_of("rms", ver, sub, "na", 0, "linear", seed) not in done:
                    Xr = get_rms_feature(ver, args.clips_dir, args.out_dir, len(df))
                    t0 = time.time()
                    res = run_linear_cv(Xr, y, frs, args.device, budget_gb=args.budget_gb, keep=args.keep)
                    if args.keep:
                        save_heads_probs(args, "rms", ver, sub, "na", 0, "linear", seed, y, frs, res)
                    rows = write_results(args.out_dir, "rms", ver, sub, "na", 0, "linear", seed, y, frs, res)
                    log(f"rms {ver}/{sub}/s{seed}: acc={np.mean([r['acc'] for r in rows]):.4f} "
                        f"C={[r['C'] for r in rows]} dt={time.time()-t0:.1f}s", fh)
                if "linear" not in args.probes:
                    continue
                for enc in args.encoders:
                    for pool, layer in store.configs(enc, ver, args.pools, args.layers):
                        if key_of(enc, ver, sub, pool, layer, "linear", seed) in done:
                            continue
                        X = store.get(enc, ver, pool, layer)
                        t0 = time.time()
                        res = run_linear_cv(X, y, frs, args.device, budget_gb=args.budget_gb, keep=args.keep)
                        if args.keep:
                            save_heads_probs(args, enc, ver, sub, pool, layer, "linear", seed, y, frs, res)
                        rows = write_results(args.out_dir, enc, ver, sub, pool, layer, "linear", seed, y, frs, res)
                        nc = sum(not r["converged"] for r in res)
                        log(f"linear {enc}/{ver}/{sub}/{pool}/L{layer}/s{seed}: "
                            f"acc={np.mean([r['acc'] for r in rows]):.4f} "
                            f"val={np.mean([r['val_acc'] for r in rows]):.4f} C={[r['C'] for r in rows]} "
                            f"maxgnorm={max(r['gnorm'] for r in res):.2e} nonconv={nc} dt={time.time()-t0:.1f}s", fh)


def best_linear_layers(results_csv):
    d = pd.read_csv(results_csv)
    d = d[(d.probe == "linear") & (d.encoder != "rms")]
    g = d.groupby(["encoder", "version", "subset", "pool", "layer"])["val_acc"].mean().reset_index()
    best = {}
    for (enc, ver, sub, pool), gg in g.groupby(["encoder", "version", "subset", "pool"]):
        gg = gg.sort_values(["val_acc", "layer"], ascending=[False, True])
        best[(enc, ver, sub, pool)] = int(gg.iloc[0]["layer"])
    return best


def stage_mlp(args, df, splits, store, fh):
    path = os.path.join(args.out_dir, "results.csv")
    done = done_keys(path)
    best = best_linear_layers(path)
    json.dump({"|".join(k): v for k, v in best.items()}, open(os.path.join(args.out_dir, "mlp_layers.json"), "w"),
              indent=2)
    y = df["y"].values
    for (enc, ver, sub, pool), layer in sorted(best.items()):
        if enc not in args.encoders or ver not in args.versions or sub not in args.subsets:
            continue
        if pool not in args.pools and pool != "na":
            continue
        mask = subset_mask(df, sub)
        X = store.get(enc, ver, pool, layer)
        for seed in args.seeds:
            if key_of(enc, ver, sub, pool, layer, "mlp", seed) in done:
                continue
            frs = fold_rows_for(df, splits, mask, seed)
            t0 = time.time()
            res = run_mlp_cv(X, y, frs, args.device, seed=seed, keep=args.keep)
            if args.keep:
                save_heads_probs(args, enc, ver, sub, pool, layer, "mlp", seed, y, frs, res)
            rows = write_results(args.out_dir, enc, ver, sub, pool, layer, "mlp", seed, y, frs, res)
            log(f"mlp {enc}/{ver}/{sub}/{pool}/L{layer}/s{seed}: acc={np.mean([r['acc'] for r in rows]):.4f} "
                f"val={np.mean([r['val_acc'] for r in rows]):.4f} ep={[r['epochs'] for r in rows]} "
                f"dt={time.time()-t0:.1f}s", fh)


def stage_perm(args, df, splits, store, fh):
    path = os.path.join(args.out_dir, "results.csv")
    d = pd.read_csv(path)
    d = d[(d.version == args.perm_version) & (d.subset == args.perm_subset) & (d.probe.isin(args.perm_probes))
          & (d.encoder != "rms")]
    if args.perm_config:
        enc, pool, layer, probe = args.perm_config.split(",")
        layer = int(layer)
        sel_how = "user"
    else:
        crit = "val_acc" if args.perm_select == "val" else "acc"
        g = d.groupby(["encoder", "pool", "layer", "probe"])[crit].mean().reset_index()
        g = g.sort_values([crit, "encoder", "pool", "layer", "probe"], ascending=[False, True, True, True, True])
        enc, pool, layer, probe = g.iloc[0][["encoder", "pool", "layer", "probe"]]
        layer = int(layer)
        sel_how = f"max mean {crit}"
    seed = args.seeds[0]
    obs_rows = d[(d.encoder == enc) & (d.pool == pool) & (d.layer == layer) & (d.probe == probe)
                 & (d.seed == seed)].sort_values("fold")
    mask = subset_mask(df, args.perm_subset)
    frs = fold_rows_for(df, splits, mask, seed)
    X = store.get(enc, args.perm_version, pool, layer)
    y = df["y"].values
    obj_codes = pd.factorize(df["name"])[0]
    fixed_C = [float(c) for c in obs_rows["C"].values] if probe == "linear" else None
    fixed_ep = [int(e) for e in obs_rows["epochs"].values] if probe == "mlp" else None
    if probe == "linear":
        res = run_linear_cv(X, y, frs, args.device, fixed_C=None if args.perm_mode == "full" else fixed_C,
                            budget_gb=args.budget_gb)
    else:
        res = run_mlp_cv(X, y, frs, args.device, seed=seed,
                         fixed_epochs=None if args.perm_mode == "full" else fixed_ep)
    obs_fold = [float(np.mean(r["pred"] == y[fr["test"]])) for r, fr in zip(res, frs)]
    observed = float(np.mean(obs_fold))
    log(f"perm config {enc}/{args.perm_version}/{args.perm_subset}/{pool}/L{layer}/{probe} ({sel_how}); "
        f"observed={observed:.4f} (results.csv fold mean={obs_rows['acc'].mean():.4f})", fh)
    null = permutation_test(X, y, obj_codes, frs, probe, args.device, n_perm=args.n_perm,
                            perm_seed=args.perm_seed, mode=args.perm_mode, fixed_C=fixed_C, fixed_epochs=fixed_ep,
                            seed=seed,
                            batch=args.perm_batch, budget_gb=args.budget_gb, fh=fh, perm_rows=np.where(mask)[0])
    p = perm_p_value(observed, null)
    tag = args.perm_tag
    np.save(os.path.join(args.out_dir, f"perm_null{tag}.npy"), null)
    out = dict(encoder=enc, version=args.perm_version, subset=args.perm_subset, pool=pool, layer=layer, probe=probe,
               seed=int(seed), selected_by=sel_how, observed_acc=observed, observed_fold_acc=obs_fold,
               results_csv_fold_acc=[float(a) for a in obs_rows["acc"].values], fixed_C=fixed_C,
               fixed_epochs=fixed_ep, perm_mode=args.perm_mode, n_perm=int(args.n_perm),
               perm_seed=int(args.perm_seed),
               null_mean=float(null.mean()), null_std=float(null.std()), null_q95=float(np.quantile(null, 0.95)),
               null_max=float(null.max()), p_value=p, chance=1.0 / N_CLASS,
               p_formula="(1 + #{null >= observed}) / (1 + n_perm)",
               permutation="distance labels shuffled within each object, among the rows of the subset only")
    json.dump(out, open(os.path.join(args.out_dir, f"perm_test{tag}.json"), "w"), indent=2)
    log(f"perm done: observed={observed:.4f} null mean={null.mean():.4f} q95={out['null_q95']:.4f} p={p:.4g}", fh)
    return out


def stage_summary(args):
    path = os.path.join(args.out_dir, "results.csv")
    d = pd.read_csv(path)
    cms = []
    cache = {}
    for r in d.itertuples(index=False):
        f = os.path.join(args.out_dir, "confusion",
                         f"{r.encoder}_{r.version}_{r.subset}_{r.pool}_L{r.layer}_{r.probe}_s{r.seed}.npy")
        if f not in cache:
            cache[f] = np.load(f)
        cms.append(cache[f][int(r.fold)])
    np.save(os.path.join(args.out_dir, "confusion_all.npy"), np.stack(cms))
    grp = ["encoder", "version", "subset", "pool", "layer", "probe"]
    s = d.groupby(grp).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), macro_f1_mean=("macro_f1", "mean"),
                           val_acc_mean=("val_acc", "mean"), n_runs=("acc", "size"),
                           n_nonconverged=("converged", lambda c: int((~c.astype(bool)).sum()))).reset_index()
    ss = d.groupby(grp + ["seed"])["acc"].mean().groupby(grp).std().rename("acc_std_over_seeds").reset_index()
    s = s.merge(ss, on=grp, how="left")
    s.to_csv(os.path.join(args.out_dir, "summary_by_layer.csv"), index=False)
    best = []
    for key, gg in s.groupby(["encoder", "version", "subset", "pool", "probe"]):
        gv = gg.sort_values(["val_acc_mean", "layer"], ascending=[False, True]).iloc[0]
        row = dict(zip(["encoder", "version", "subset", "pool", "probe"], key))
        row.update(best_layer_by_val=int(gv["layer"]), acc_mean=gv["acc_mean"], acc_std=gv["acc_std"],
                   acc_std_over_seeds=gv["acc_std_over_seeds"], macro_f1_mean=gv["macro_f1_mean"],
                   val_acc_mean=gv["val_acc_mean"], n_runs=int(gv["n_runs"]),
                   n_nonconverged=int(gv["n_nonconverged"]))
        gt = gg.sort_values(["acc_mean", "layer"], ascending=[False, True]).iloc[0]
        row.update(oracle_layer_by_test=int(gt["layer"]), oracle_acc_mean=gt["acc_mean"])
        best.append(row)
    pd.DataFrame(best).to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    return s, pd.DataFrame(best)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="generate and use synthetic data (outputs/ri_probe/fake_dist/)")
    ap.add_argument("--fake_layers", type=int, default=2)
    ap.add_argument("--fake_dim", type=int, default=64)
    ap.add_argument("--fake_signal", type=float, default=0.35)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--emb_dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--clips_dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--stage", default="all", choices=["splits", "linear", "mlp", "perm", "summary", "all"])
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    ap.add_argument("--versions", nargs="+", default=VERSIONS)
    ap.add_argument("--subsets", nargs="+", default=SUBSETS)
    ap.add_argument("--pools", nargs="+", default=POOLS)
    ap.add_argument("--layers", nargs="+", type=int, default=None)
    ap.add_argument("--probes", nargs="+", default=["rms", "linear"], help="what the linear stage runs: rms / linear")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--perm_seed", type=int, default=12345)
    ap.add_argument("--perm_batch", type=int, default=50)
    ap.add_argument("--perm_version", default="norm")
    ap.add_argument("--perm_subset", default="mic7")
    ap.add_argument("--perm_select", default="val", choices=["val", "test"])
    ap.add_argument("--perm_config", default="", help="encoder,pool,layer,probe (empty = automatic selection)")
    ap.add_argument("--perm_mode", default="full", choices=["full", "fixed"],
                    help="full = null runs the complete pipeline (C selection / early stopping); fixed = observed per-fold C / epoch (approximate, faster)")
    ap.add_argument("--perm_probes", nargs="+", default=["linear", "mlp"], help="candidate probes for automatic configuration selection")
    ap.add_argument("--perm_tag", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--budget_gb", type=float, default=6.0)
    ap.add_argument("--save_heads", default="", help="optional: save the readout head of every run (fold) to this directory + index.csv")
    ap.add_argument("--save_probs", default="", help="optional: save the 4-bin test-clip probabilities of every (configuration, seed) as npz to this directory + index.csv")
    args = ap.parse_args(argv)
    args.save_heads = os.path.abspath(args.save_heads) if args.save_heads else ""
    args.save_probs = os.path.abspath(args.save_probs) if args.save_probs else ""
    args.keep = bool(args.save_heads or args.save_probs)

    import torch
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    if args.fake:
        args.emb_dir = args.clips_dir = FAKE_DIR
        if args.out_dir == DEFAULT_OUT_DIR:
            args.out_dir = os.path.join(FAKE_DIR, "results")
        if not os.path.exists(os.path.join(FAKE_DIR, "fake_meta.json")):
            make_fake(FAKE_DIR, n_layers=args.fake_layers, dim=args.fake_dim, signal=args.fake_signal)
        args.manifest = os.path.join(FAKE_DIR, "manifest_fake.csv")
    real_ri = os.path.realpath(os.path.join(ROOT, "outputs", "ri"))
    if os.path.realpath(args.out_dir).startswith(real_ri + os.sep) or os.path.realpath(args.out_dir) == real_ri:
        raise SystemExit("refusing to write into outputs/ri/ (feature directory)")
    os.makedirs(args.out_dir, exist_ok=True)
    fh = open(os.path.join(args.out_dir, "exec_log.txt"), "a")
    log(f"START argv={sys.argv[1:] if argv is None else argv} device={args.device} out={args.out_dir}", fh)

    df = load_manifest(args.manifest)
    splits, strata = build_splits(df, args.n_folds, args.split_seed, args.seeds)
    recs, ok = check_splits(df, splits, strata)
    pd.DataFrame(recs).to_csv(os.path.join(args.out_dir, "split_check.csv"), index=False)
    json.dump(dict(manifest=os.path.abspath(args.manifest), n_folds=args.n_folds, split_seed=args.split_seed,
                   val_frac=VAL_FRAC, strata=strata, splits=splits),
              open(os.path.join(args.out_dir, "splits.json"), "w"), indent=1)
    log(f"splits: {len(splits)} (fold,seed); all checks ok={ok}", fh)
    if not ok:
        raise SystemExit("split self-check failed, see split_check.csv")
    if args.stage == "splits":
        return
    store = EmbStore(args.emb_dir, len(df))
    t0 = time.time()
    if args.stage in ("linear", "all"):
        stage_linear(args, df, splits, store, fh)
    if args.stage in ("mlp", "all"):
        stage_mlp(args, df, splits, store, fh)
    if args.stage in ("perm", "all"):
        stage_perm(args, df, splits, store, fh)
    if args.stage in ("summary", "all"):
        stage_summary(args)
    log(f"END stage={args.stage} dt={time.time()-t0:.0f}s", fh)
    fh.close()


if __name__ == "__main__":
    main()
