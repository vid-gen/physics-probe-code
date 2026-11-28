#!/usr/bin/env python
"""ri_material_multiclass.py -- RealImpact probe pipeline, step 5B: four-class material classification probe.

Data
  manifest : data/manifest_realimpact_full.csv, rows with in_material_exp==1: 28 objects x 600 clips = 16800 rows;
             the original manifest row numbers are kept to index emb (emb rows are aligned with the manifest).
  labels   : material_v2 in MATERIALS = [Ceramic, Metal, Plastic, Glass] -> classes 0..3
  emb      : <emb_dir>/emb_{beats,beats_rand}_{raw,norm}.npy (20400,13,2,768) fp16; axis 1 = layer, axis 2 = [mean, onset]
             <emb_dir>/emb_logmel_{raw,norm}.npy (20400,128)         -> pool="na", layer=0

Splits (not regenerated)
  the 5 folds with split=="looobj" of outputs/ri_probe/material_l4812/splits.json are read directly:
    train = inner-training objects, val = validation objects (only used to choose C / layer / MLP early stopping),
    test = test objects (evaluated once).

Probes (reuse the GPU implementation of src/ri_distance_probe.py, imported unchanged; both use 4 classes)
  linear : multinomial logistic regression mean CE + ||W||^2/(2 C M) (intercept not penalised), GPU batched L-BFGS, fp64,
           tol 1e-9, max_iter 20000. Features z-scored with training rows; C in {0.01,0.1,1,10} chosen on train -> val
           (highest validation clip accuracy, ties -> smaller C), refitted with the chosen C on train+val, test fold evaluated
           once. Deterministic (zero init) -> only seed 0.
  mlp    : D -> 256 -> ReLU -> 4, Adam lr 1e-3, batch 256, at most 200 epochs, early stopping on validation clip accuracy with
           patience 10; the best validation epoch is evaluated on test; trained on train only; z-score with train statistics.
           seeds 0,1,2.
  majority: majority-class baseline = majority class of the train+val objects of each fold (Ceramic in every fold).
  No class weighting.

Metrics
  per clip: acc, macro-F1, per-material recall, 4x4 confusion matrix (rows = true, columns = predicted);
  per object: majority vote over the 600 clip predictions of each test object (ties -> smallest class id) -> object acc and
  4x4 object confusion matrix.
  results.csv has one row per (configuration, seed, fold); per-fold macro-F1 averages only over the true classes present in
  that test fold (Glass is not in every fold).
  summary.csv (main table) has one row per (encoder,version,pool,layer,probe): the 5 test folds are concatenated into
  out-of-fold predictions for the 28 objects / 16800 clips and pooled metrics are computed (macro-F1 over 4 classes);
  MLP = mean +- std over 3 seeds; val_selected=1 marks the layer with the highest mean validation accuracy within
  (encoder,version,pool,probe) (ties -> smaller layer).

Outputs (--out_dir, default outputs/ri_probe/material_multiclass/)
  results.csv, summary.csv, confusion_segment.npy / confusion_object.npy (aligned with results.csv, (n,4,4)),
  confusion_pooled_segment.npy / confusion_pooled_object.npy (aligned with summary.csv; MLP = seed mean),
  pred_oof.npy (n_keys,16800) int8 + pred_index.csv (out-of-fold clip predictions per (configuration, seed), row order = rows.csv),
  rows.csv (manifest row, object, material and test fold of the 16800 rows),
  per_object.csv (best beats configuration, chosen by validation acc) / per_object_all.csv (all configurations),
  split_check.csv, bootstrap.json (object-level bootstrap), exec_log.txt, run_config.json.

Optional outputs added for the release (without these switches the behaviour and outputs are bit-identical to the original)
  --save_heads DIR : one DIR/<enc>_<ver>_looobj_<pool>_L<real layer>_<probe>_s<seed>.pt per (configuration, seed) (5 folds):
                     linear = W[4,D]/b[4] float64, chosen C, standardisation mean/std (train+val statistics);
                     mlp = state_dict of nn.Sequential(Linear(D,256),ReLU,Linear(256,4)) (float32) + architecture
                           hyper-parameters + mean/std (inner-train statistics) + best_epoch; majority = majority class.
                     DIR/index.csv has one row per (configuration, seed, fold) (test metrics and source results.csv).
                     Real layers come from emb_<enc>_layer_map.json (Whisper/Qwen stored layers 2/4/6/8 = layers 8/16/24/32);
                     results.csv keeps the stored layer.
  --save_probs DIR : one DIR/<same name>.npz per (configuration, seed): probs [16800,4] float16 (out-of-fold, row order =
                     rows.csv), row, emb_row int32, y int8, fold int8, seed; DIR/index.csv.
                     With the switch on, the MLP uses _train_mlp_batched_keep (a line-by-line copy of RD.train_mlp_batched
                     that also returns weights and probabilities).
  --ref_encoders / --compare_encoders : reference and comparison encoders of per_object.csv / bootstrap.json in the summary
                     stage (default beats / beats_rand logmel = original behaviour); with several references per_object.csv
                     is stacked (column misclf_rate_all_enc_cfgs = error rate over all configurations of the same encoder),
                     bootstrap.json = {"per_encoder": {enc: original structure}}.
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ri_distance_probe as RD

MATERIALS = ["Ceramic", "Metal", "Plastic", "Glass"]
K = len(MATERIALS)
assert K == RD.N_CLASS, "the LBFGS / MLP implementation of ri_distance_probe is fixed to 4 classes"
C_GRID = [0.01, 0.1, 1.0, 10.0]
POOLS = ["mean", "onset"]
ENCODERS = ["beats", "beats_rand", "logmel"]
VERSIONS = ["raw", "norm"]
LAYERS = [4, 8, 12]

DEFAULT_MANIFEST = os.path.join(ROOT, "data", "manifest_realimpact_full.csv")
DEFAULT_EMB_DIR = os.path.join(ROOT, "outputs", "ri")
DEFAULT_SPLITS = os.path.join(ROOT, "outputs", "ri_probe", "material_l4812", "splits.json")
DEFAULT_OUT_DIR = os.path.join(ROOT, "outputs", "ri_probe", "material_multiclass")

RESULT_COLS = (["encoder", "version", "pool", "layer", "probe", "fold", "seed", "acc", "macro_f1", "obj_acc",
                "val_acc", "C", "epochs", "n_train", "n_val", "n_test", "n_test_obj", "converged", "gnorm", "n_iter"]
               + [f"recall_{m}" for m in MATERIALS])
CFG_COLS = ["encoder", "version", "pool", "layer", "probe"]


def log(msg, fh=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def load_material_df(path):
    df = pd.read_csv(path)
    need = ["clip_id", "name", "material_v2", "in_material_exp"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"manifest is missing columns {miss}")
    df = df.reset_index(drop=True)
    df["emb_row"] = np.arange(len(df))
    d = df[df["in_material_exp"].astype(int) == 1].copy().reset_index(drop=True)
    bad = set(d["material_v2"]) - set(MATERIALS)
    if bad:
        raise ValueError(f"unexpected materials in the material set {bad}")
    d["y"] = d["material_v2"].map({m: i for i, m in enumerate(MATERIALS)}).astype(int)
    return d


def object_materials(d):
    g = d.groupby("name")["material_v2"].agg(lambda s: sorted(set(s)))
    for n, v in g.items():
        if len(v) != 1:
            raise ValueError(f"material of object {n} is not unique {v}")
    return {n: v[0] for n, v in g.items()}


def load_looobj_splits(path):
    sp = json.load(open(path))
    out = [dict(fold=int(s["fold"]), train=sorted(s["train"]), val=sorted(s["val"]), test=sorted(s["test"]))
           for s in sp if s["split"] == "looobj"]
    out.sort(key=lambda s: s["fold"])
    if not out:
        raise ValueError(f"no looobj split in {path}")
    return out


def check_splits(splits, obj_mat):
    """Test objects disjoint across folds and covering every object once; train/val/test pairwise disjoint within a fold and
    their union = all objects; every test fold has >= 3 classes; training contains all 4 classes. Returns (records, ok)."""
    objs = set(obj_mat)
    tests = [set(s["test"]) for s in splits]
    pair_inter = max([len(tests[a] & tests[b]) for a in range(len(tests)) for b in range(len(tests)) if a != b] or [0])
    cover = set().union(*tests) == objs and sum(len(t) for t in tests) == len(objs)
    recs, ok_all = [], True
    for s in splits:
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        cnt = lambda S: {m: sum(obj_mat[o] == m for o in S) for m in MATERIALS}
        r = dict(fold=s["fold"], n_train_obj=len(tr), n_val_obj=len(va), n_test_obj=len(te),
                 train_x_val=len(tr & va), train_x_test=len(tr & te), val_x_test=len(va & te),
                 union_is_all=int((tr | va | te) == objs), unknown_objs=len((tr | va | te) - objs),
                 max_pairwise_test_fold_inter=pair_inter, folds_cover_all_once=int(cover),
                 test_n_classes=sum(v > 0 for v in cnt(te).values()),
                 trainval_n_classes=sum(v > 0 for v in cnt(tr | va).values()),
                 train_n_classes=sum(v > 0 for v in cnt(tr).values()),
                 test_materials=json.dumps(cnt(te)), train_materials=json.dumps(cnt(tr)),
                 val_materials=json.dumps(cnt(va)), test_objects=";".join(sorted(te)))
        ok = (r["train_x_val"] == 0 and r["train_x_test"] == 0 and r["val_x_test"] == 0 and r["union_is_all"] == 1
              and r["unknown_objs"] == 0 and pair_inter == 0 and cover and r["test_n_classes"] >= 3
              and r["train_n_classes"] == K)
        r["ok"] = int(ok)
        ok_all &= ok
        recs.append(r)
    return recs, bool(ok_all)


def fold_rows(d, splits):
    """Row indices per fold (0..len(d)-1 of d): inner (= train) / val / train (= train+val) / test."""
    name = d["name"].values
    out = []
    for s in splits:
        inner = np.where(np.isin(name, s["train"]))[0]
        val = np.where(np.isin(name, s["val"]))[0]
        test = np.where(np.isin(name, s["test"]))[0]
        out.append(dict(inner=inner, val=val, train=np.sort(np.concatenate([inner, val])), test=test))
    return out


def confusion(y, p):
    return np.bincount(np.asarray(y) * K + np.asarray(p), minlength=K * K).reshape(K, K)


def f1_per_class(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def macro_f1(cm, classes=None):
    """classes=None: average over all 4 classes; otherwise only over the given classes (per fold: the true classes present in that test fold)."""
    f = f1_per_class(cm)
    idx = list(range(K)) if classes is None else list(classes)
    return float(np.mean(f[idx])) if idx else float("nan")


def recalls(cm):
    cm = np.asarray(cm, dtype=float)
    den = cm.sum(1)
    return np.where(den > 0, np.diag(cm) / np.where(den > 0, den, 1), np.nan)


def object_votes(names, y, pred):
    """Majority vote per object (ties -> smallest class id). Returns DataFrame(name, y, vote, seg_acc, n, cnt_0..cnt_3)."""
    df = pd.DataFrame(dict(name=names, y=y, p=pred))
    rows = []
    for n, g in df.groupby("name", sort=True):
        c = np.bincount(g["p"].values, minlength=K)
        yy = g["y"].values
        if len(set(yy)) != 1:
            raise ValueError(f"label of object {n} is not unique")
        rows.append(dict(name=n, y=int(yy[0]), vote=int(np.argmax(c)), seg_acc=float(np.mean(g["p"].values == yy)),
                         n=len(g), **{f"cnt_{MATERIALS[k]}": int(c[k]) for k in range(K)}))
    return pd.DataFrame(rows)


def fold_metrics(y, pred, names):
    cm = confusion(y, pred)
    present = sorted(set(np.asarray(y).tolist()))
    ov = object_votes(names, y, pred)
    cmo = confusion(ov["y"].values, ov["vote"].values)
    return dict(acc=float(np.mean(pred == y)), macro_f1=macro_f1(cm, present), obj_acc=float(np.mean(ov.vote == ov.y)),
                recall=recalls(cm), cm=cm, cm_obj=cmo, n_test_obj=len(ov))


def _std_params(Xtr):
    """Same mean / std as RD._standardize (only used to save readout heads, not in the computation)."""
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def _softmax_np(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def run_linear_multi(Xs, y, frs, device, C_grid=C_GRID, budget_gb=6.0, keep=False):
    """Xs: list of [N,D] features (same labels y, same folds). All (feature, fold, C) are fitted in one batched L-BFGS.
    Returns list (per feature) of list (per fold) of dict(C, val_acc, pred, n_iter, gnorm, converged).
    With keep=True (--save_heads/--save_probs) every fold also has head=dict(W,b,mean,std,C) and prob=[n_test,4]; the computation is unchanged."""
    probs, meta, stdv = [], [], {}
    for i, X in enumerate(Xs):
        for f, fr in enumerate(frs):
            stdv[(i, f)] = RD._standardize(X[fr["inner"]], X[fr["val"]])
            for C in C_grid:
                probs.append((stdv[(i, f)][0], y[fr["inner"]], C))
                meta.append((i, f, C))
    fits = RD.fit_softmax_many(probs, device, tol=RD.LBFGS_TOL, max_iter=RD.LBFGS_MAX_ITER, budget_gb=budget_gb)
    best, sel_info = {}, {}
    for (i, f, C), (W, b, info) in zip(meta, fits):
        va = float(np.mean(RD._predict(W, b, stdv[(i, f)][1]) == y[frs[f]["val"]]))
        if (i, f) not in best or va > best[(i, f)][1]:
            best[(i, f)] = (C, va)
        sel_info.setdefault((i, f), []).append(bool(info["converged"]))
    del stdv
    probs, meta, stdt = [], [], {}
    for i, X in enumerate(Xs):
        for f, fr in enumerate(frs):
            stdt[(i, f)] = RD._standardize(X[fr["train"]], X[fr["test"]])
            probs.append((stdt[(i, f)][0], y[fr["train"]], best[(i, f)][0]))
            meta.append((i, f))
    fits = RD.fit_softmax_many(probs, device, tol=RD.LBFGS_TOL, max_iter=RD.LBFGS_MAX_ITER, budget_gb=budget_gb)
    out = [[None] * len(frs) for _ in Xs]
    for (i, f), (W, b, info) in zip(meta, fits):
        out[i][f] = dict(C=best[(i, f)][0], val_acc=best[(i, f)][1], pred=RD._predict(W, b, stdt[(i, f)][1]),
                         n_iter=int(info["n_iter"]), gnorm=float(info["gnorm"]),
                         converged=bool(info["converged"]) and all(sel_info[(i, f)]), epochs=-1)
        if keep:
            mu, sd = _std_params(Xs[i][frs[f]["train"]])
            out[i][f]["head"] = dict(W=np.asarray(W, dtype=np.float64), b=np.asarray(b, dtype=np.float64),
                                     mean=mu, std=sd, C=float(best[(i, f)][0]))
            out[i][f]["prob"] = _softmax_np(stdt[(i, f)][1] @ W.T + b)
    return out


def _train_mlp_batched_keep(problems, device, seed=0, hidden=RD.MLP_HIDDEN, lr=RD.MLP_LR, bs=RD.MLP_BS,
                            max_epochs=RD.MLP_MAX_EPOCHS, patience=RD.MLP_PATIENCE):
    """Line-by-line copy of RD.train_mlp_batched (early-stopping branch) that also returns the best validation snapshot weights and
    the test softmax probabilities. Only used with --save_heads/--save_probs; computation order and random stream are identical
    (self-test: results.csv bit-identical with and without the switches)."""
    import torch
    N_CLASS = RD.N_CLASS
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
    n_ep = max_epochs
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
            if not bool(active.any()):
                break
    with torch.no_grad():
        lt = fwd(Xte, snap)
        pt = lt.argmax(2).cpu().numpy()
        pr = torch.softmax(lt, dim=2).cpu().numpy()
        sw = [q.detach().cpu() for q in snap]
    out = []
    for g, p in enumerate(problems):
        n = p["Xte"].shape[0]
        out.append(dict(pred=pt[g, :n], prob=pr[g, :n], val_acc=float(best_acc[g]), best_epoch=int(best_ep[g]),
                        stop_epoch=int(stop_ep[g]),
                        state_dict={"0.weight": sw[0][g].T.contiguous().clone(), "0.bias": sw[1][g].clone(),
                                    "2.weight": sw[2][g].T.contiguous().clone(), "2.bias": sw[3][g].clone()}))
    return out


def run_mlp_multi(Xs, y, frs, device, seed=0, keep=False, **kw):
    """Xs: list of [N,D]. All (feature, fold) problems are trained in one batched MLP run (independent parameters / early stopping).
    With keep=True the line-by-line copy _train_mlp_batched_keep is used and every fold also has head (state_dict +
    standardisation + architecture hyper-parameters) and prob."""
    probs, meta = [], []
    for i, X in enumerate(Xs):
        for f, fr in enumerate(frs):
            a, b, c = RD._standardize(X[fr["inner"]], X[fr["val"]], X[fr["test"]])
            probs.append(dict(Xtr=a.astype(np.float32), ytr=y[fr["inner"]], Xva=b.astype(np.float32),
                              yva=y[fr["val"]], Xte=c.astype(np.float32)))
            meta.append((i, f))
    outs = (_train_mlp_batched_keep if keep else RD.train_mlp_batched)(probs, device, seed=seed, **kw)
    res = [[None] * len(frs) for _ in Xs]
    for (i, f), o in zip(meta, outs):
        res[i][f] = dict(C=float("nan"), val_acc=o["val_acc"], pred=o["pred"], n_iter=-1, gnorm=float("nan"),
                         converged=True, epochs=o["best_epoch"])
        if keep:
            mu, sd = _std_params(Xs[i][frs[f]["inner"]])
            res[i][f]["head"] = dict(state_dict=o["state_dict"], mean=mu, std=sd, best_epoch=o["best_epoch"],
                                     stop_epoch=o["stop_epoch"],
                                     arch=dict(in_dim=int(Xs[i].shape[1]), hidden=RD.MLP_HIDDEN, out_dim=RD.N_CLASS,
                                               activation="relu", dtype="float32", lr=RD.MLP_LR, bs=RD.MLP_BS,
                                               max_epochs=RD.MLP_MAX_EPOCHS, patience=RD.MLP_PATIENCE,
                                               seed=int(seed), n_problems_in_batch=len(probs)))
            res[i][f]["prob"] = o["prob"]
    return res


def run_majority(y, frs, keep=False):
    res = []
    for fr in frs:
        maj = int(np.argmax(np.bincount(y[fr["train"]], minlength=K)))
        res.append(dict(C=float("nan"), val_acc=float(np.mean(y[fr["val"]] == maj)),
                        pred=np.full(len(fr["test"]), maj, dtype=int), n_iter=-1, gnorm=float("nan"),
                        converged=True, epochs=-1))
        if keep:
            res[-1]["head"] = dict(majority_class=maj, majority_material=MATERIALS[maj])
            res[-1]["prob"] = np.eye(K)[np.full(len(fr["test"]), maj)]
    return res


class Feats:
    def __init__(self, emb_dir, emb_rows, n_manifest):
        self.emb_dir, self.rows, self.n = emb_dir, emb_rows, n_manifest
        self.key, self.arr = None, None

    def load(self, enc, ver):
        if self.key != (enc, ver):
            self.arr = None
            a = np.load(os.path.join(self.emb_dir, f"emb_{enc}_{ver}.npy"), mmap_mode="r")
            if a.shape[0] != self.n:
                raise ValueError(f"emb_{enc}_{ver} rows {a.shape[0]} != manifest {self.n}")
            self.arr = np.ascontiguousarray(a[self.rows])
            self.key = (enc, ver)
        return self.arr

    def configs(self, enc, ver, pools, layers):
        a = self.load(enc, ver)
        if a.ndim == 2:
            return [("na", 0)]
        return [(p, l) for p in pools for l in layers if l < a.shape[1]]

    def get(self, enc, ver, pool, layer):
        a = self.load(enc, ver)
        X = np.asarray(a if a.ndim == 2 else a[:, layer, POOLS.index(pool), :], dtype=np.float64)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{enc}/{ver}/{pool}/L{layer} contains non-finite values")
        return X


def cfg_key(enc, ver, pool, layer, probe, seed):
    return f"{enc}|{ver}|{pool}|{int(layer)}|{probe}|{int(seed)}"


def real_layer_map(emb_dir, enc):
    """Stored layer -> real layer (emb_<enc>_layer_map.json; identity without that file, e.g. BEATs/AudioMAE/AST 13 layers, log-mel 0)."""
    p = os.path.join(emb_dir, f"emb_{enc}_layer_map.json")
    if os.path.exists(p):
        return {int(k): int(v) for k, v in json.load(open(p)).items()}
    return None


def _write_index(dir_, parts_sub="index_parts", name="index.csv"):
    """Merge dir_/index_parts/*.csv into dir_/index.csv (temporary file + atomic rename; safe for concurrent processes, last merge wins)."""
    import glob
    fs = sorted(glob.glob(os.path.join(dir_, parts_sub, "*.csv")))
    if not fs:
        return 0
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    tmp = os.path.join(dir_, f".{name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(dir_, name))
    return len(df)


class Saver:
    """--save_heads / --save_probs: one file per (configuration, seed) (5 folds) + one index part per file (index_parts/).
    head: <heads_dir>/<enc>_<ver>_looobj_<pool>_L<real layer>_<probe>_s<seed>.pt
    probabilities: <probs_dir>/<same name>.npz (out-of-fold, row order = rows.csv). Written before results.csv, so finished keys
    of a resumed run always have head / probability files."""
    EXP = "material_multiclass"

    def __init__(self, heads_dir, probs_dir, emb_dir, out_dir):
        self.heads_dir, self.probs_dir, self.emb_dir = heads_dir, probs_dir, emb_dir
        self.res_path = os.path.abspath(os.path.join(out_dir, "results.csv"))
        import hashlib
        self.src_tag = hashlib.md5(self.res_path.encode()).hexdigest()[:8]
        self.lmaps = {}
        for dd in (heads_dir, probs_dir):
            if dd:
                os.makedirs(os.path.join(dd, "index_parts"), exist_ok=True)

    def real_layer(self, enc, layer):
        if enc not in self.lmaps:
            self.lmaps[enc] = real_layer_map(self.emb_dir, enc)
        m = self.lmaps[enc]
        return int(layer) if m is None else int(m[int(layer)])

    def stem(self, enc, ver, pool, layer, probe, seed):
        return f"{enc}_{ver}_looobj_{pool}_L{self.real_layer(enc, layer)}_{probe}_s{int(seed)}"

    def save(self, d, frs, enc, ver, pool, layer, probe, seed, res, rows):
        import torch
        stem = self.stem(enc, ver, pool, layer, probe, seed)
        lr = self.real_layer(enc, layer)
        base = dict(experiment=self.EXP, encoder=enc, version=ver, split="looobj", pool=pool, layer=int(layer),
                    layer_real=lr, probe=probe, seed=int(seed))
        names = d["name"].values
        if self.heads_dir:
            folds = []
            for f, (fr, r) in enumerate(zip(frs, res)):
                h = dict(r["head"])
                for k in ("W", "b", "mean", "std"):
                    if k in h:
                        h[k] = torch.as_tensor(np.asarray(h[k]))
                folds.append(dict(fold=f, test_objects=sorted(set(names[fr["test"]])), **h))
            feat = (f"emb_{enc}_{ver}.npy" if enc == "majority" or pool == "na"
                    else f"emb_{enc}_{ver}.npy[:, {int(layer)}, {POOLS.index(pool)}, :]")
            std_rows = {"linear": "train+val objects (the refit training rows)", "mlp": "inner-training objects (without validation)"}.get(probe, "")
            obj = dict(base, materials=MATERIALS, feature=("none" if enc == "majority" else feat),
                       standardize=("" if probe == "majority" else f"(x - mean) / std; statistics from {std_rows}; float64"),
                       predict={"linear": "argmax(z @ W.T + b)", "mlp": "argmax(MLP(float32(z)))",
                                "majority": "majority_class"}[probe], folds=folds,
                       source_results_csv=self.res_path)
            torch.save(obj, os.path.join(self.heads_dir, stem + ".pt"))
            idx = [dict(base, fold=r["fold"], head_file=stem + ".pt", source_results_csv=self.res_path,
                        C=r["C"], epochs=r["epochs"], val_acc=r["val_acc"], acc=r["acc"], macro_f1=r["macro_f1"],
                        obj_acc=r["obj_acc"]) for r in rows]
            pd.DataFrame(idx).to_csv(os.path.join(self.heads_dir, "index_parts", f"{stem}__{self.src_tag}.csv"),
                                     index=False)
        if self.probs_dir:
            n = len(d)
            P = np.full((n, K), np.nan, dtype=np.float32)
            fold_of = np.full(n, -1, dtype=np.int8)
            for f, (fr, r) in enumerate(zip(frs, res)):
                P[fr["test"]] = np.asarray(r["prob"], dtype=np.float32)
                fold_of[fr["test"]] = f
            np.savez(os.path.join(self.probs_dir, stem + ".npz"), probs=P.astype(np.float16),
                     row=np.arange(n, dtype=np.int32), emb_row=d["emb_row"].values.astype(np.int32),
                     y=d["y"].values.astype(np.int8), fold=fold_of, seed=np.int32(seed),
                     materials=np.array(MATERIALS))
            pd.DataFrame([dict(base, prob_file=stem + ".npz", n_rows=n, source_results_csv=self.res_path,
                               seg_acc_oof=float(np.mean(np.argmax(P, 1) == d["y"].values)))]) \
                .to_csv(os.path.join(self.probs_dir, "index_parts", f"{stem}__{self.src_tag}.csv"), index=False)

    def finalize(self):
        out = {}
        for dd in (self.heads_dir, self.probs_dir):
            if dd:
                out[dd] = _write_index(dd)
        return out


class Store:
    """Append to results.csv + finished keys (resume) + cache of out-of-fold predictions / confusion matrices (npz, one entry per key)."""

    def __init__(self, out_dir, d, frs, saver=None):
        self.out_dir, self.d, self.frs = out_dir, d, frs
        self.saver = saver
        self.res_path = os.path.join(out_dir, "results.csv")
        self.pred_dir = os.path.join(out_dir, "pred_cache")
        os.makedirs(self.pred_dir, exist_ok=True)
        self.done = set()
        if os.path.exists(self.res_path):
            r = pd.read_csv(self.res_path)
            for k, g in r.groupby(CFG_COLS + ["seed"]):
                if len(g) == len(frs) and os.path.exists(self._pf(cfg_key(*k))) and self._saved(k):
                    self.done.add(cfg_key(*k))

    def _saved(self, k):
        """With --save_heads/--save_probs a finished key also requires its head / probability files (otherwise the key is re-run)."""
        if self.saver is None:
            return True
        stem = self.saver.stem(*k)
        ok = True
        if self.saver.heads_dir:
            ok &= os.path.exists(os.path.join(self.saver.heads_dir, stem + ".pt"))
        if self.saver.probs_dir:
            ok &= os.path.exists(os.path.join(self.saver.probs_dir, stem + ".npz"))
        return ok

    def _pf(self, key):
        return os.path.join(self.pred_dir, key.replace("|", "__") + ".npz")

    def write(self, enc, ver, pool, layer, probe, seed, res):
        y, names = self.d["y"].values, self.d["name"].values
        oof = np.full(len(y), -1, dtype=np.int8)
        rows, cms, cmos = [], [], []
        for f, (fr, r) in enumerate(zip(self.frs, res)):
            p = np.asarray(r["pred"]).astype(int)
            oof[fr["test"]] = p
            m = fold_metrics(y[fr["test"]], p, names[fr["test"]])
            rows.append(dict(encoder=enc, version=ver, pool=pool, layer=int(layer), probe=probe, fold=f, seed=int(seed),
                             acc=round(m["acc"], 6), macro_f1=round(m["macro_f1"], 6), obj_acc=round(m["obj_acc"], 6),
                             val_acc=round(float(r["val_acc"]), 6), C=r["C"], epochs=r["epochs"],
                             n_train=len(fr["inner"]) if probe == "mlp" else len(fr["train"]), n_val=len(fr["val"]),
                             n_test=len(fr["test"]), n_test_obj=m["n_test_obj"], converged=bool(r["converged"]),
                             gnorm=r["gnorm"], n_iter=r["n_iter"],
                             **{f"recall_{MATERIALS[k]}": (round(float(m["recall"][k]), 6)
                                                           if np.isfinite(m["recall"][k]) else np.nan)
                                for k in range(K)}))
            cms.append(m["cm"])
            cmos.append(m["cm_obj"])
        if (oof < 0).any():
            raise RuntimeError("some rows are not covered by any test fold")
        key = cfg_key(enc, ver, pool, layer, probe, seed)
        if self.saver is not None:
            self.saver.save(self.d, self.frs, enc, ver, pool, layer, probe, seed, res, rows)
        np.savez(self._pf(key), oof=oof, cm=np.stack(cms), cm_obj=np.stack(cmos))
        new = not os.path.exists(self.res_path)
        pd.DataFrame(rows, columns=RESULT_COLS).to_csv(self.res_path, mode="a", header=new, index=False)
        self.done.add(key)
        return rows

    def load_pred(self, key):
        z = np.load(self._pf(key))
        return z["oof"].astype(int), z["cm"], z["cm_obj"]


def stage_probes(args, d, frs, store, fh):
    y = d["y"].values
    feats = Feats(args.emb_dir, d["emb_row"].values, args.n_manifest)
    keep = store.saver is not None
    if "majority" in args.probes and cfg_key("majority", "na", "na", 0, "majority", 0) not in store.done:
        rows = store.write("majority", "na", "na", 0, "majority", 0, run_majority(y, frs, keep=keep))
        log(f"majority: acc={np.mean([r['acc'] for r in rows]):.4f}", fh)
    for enc in args.encoders:
        for ver in args.versions:
            cfgs = feats.configs(enc, ver, args.pools, args.layers)
            if "linear" in args.probes:
                todo = [c for c in cfgs if cfg_key(enc, ver, c[0], c[1], "linear", 0) not in store.done]
                if todo:
                    t0 = time.time()
                    Xs = [feats.get(enc, ver, p, l) for p, l in todo]
                    res = run_linear_multi(Xs, y, frs, args.device, budget_gb=args.budget_gb, keep=keep)
                    for (p, l), r in zip(todo, res):
                        rows = store.write(enc, ver, p, l, "linear", 0, r)
                        log(f"linear {enc}/{ver}/{p}/L{l}: acc={np.mean([x['acc'] for x in rows]):.4f} "
                            f"val={np.mean([x['val_acc'] for x in rows]):.4f} C={[x['C'] for x in rows]} "
                            f"maxg={max(x['gnorm'] for x in r):.1e} nonconv={sum(not x['converged'] for x in r)}", fh)
                    log(f"linear {enc}/{ver}: {len(todo)} configs dt={time.time()-t0:.0f}s", fh)
                    del Xs
            if "mlp" in args.probes:
                for seed in args.seeds:
                    todo = [c for c in cfgs if cfg_key(enc, ver, c[0], c[1], "mlp", seed) not in store.done]
                    if not todo:
                        continue
                    t0 = time.time()
                    Xs = [feats.get(enc, ver, p, l) for p, l in todo]
                    res = run_mlp_multi(Xs, y, frs, args.device, seed=seed, keep=keep)
                    for (p, l), r in zip(todo, res):
                        rows = store.write(enc, ver, p, l, "mlp", seed, r)
                        log(f"mlp {enc}/{ver}/{p}/L{l}/s{seed}: acc={np.mean([x['acc'] for x in rows]):.4f} "
                            f"val={np.mean([x['val_acc'] for x in rows]):.4f} ep={[x['epochs'] for x in rows]}", fh)
                    log(f"mlp {enc}/{ver}/s{seed}: {len(todo)} configs dt={time.time()-t0:.0f}s", fh)
                    del Xs
    if keep:
        log(f"saved heads/probs index rows: {store.saver.finalize()}", fh)


def pooled_metrics(y, names, oof):
    cm = confusion(y, oof)
    ov = object_votes(names, y, oof)
    cmo = confusion(ov["y"].values, ov["vote"].values)
    rec = recalls(cm)
    return dict(seg_acc=float(np.mean(oof == y)), macro_f1=macro_f1(cm), obj_acc=float(np.mean(ov.vote == ov.y)),
                obj_macro_f1=macro_f1(cmo), **{f"recall_{MATERIALS[k]}": float(rec[k]) for k in range(K)},
                cm=cm, cm_obj=cmo, votes=ov)


def bootstrap_diff(acc_a, acc_b, n_boot, seed):
    """Object-level bootstrap: acc_a/acc_b are per-object clip accuracies (600 clips per object, equal weights -> pooled acc = object mean)."""
    rng = np.random.default_rng(seed)
    n = len(acc_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diff = acc_a[idx].mean(1) - acc_b[idx].mean(1)
    obs = float(np.mean(acc_a) - np.mean(acc_b))
    return dict(observed_diff=obs, ci95=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                p_one_sided_le0=float((1 + np.sum(diff <= 0)) / (1 + n_boot)), n_boot=int(n_boot), seed=int(seed),
                boot_mean=float(diff.mean()), boot_std=float(diff.std()))


def stage_summary(args, d, frs, store, fh):
    y, names = d["y"].values, d["name"].values
    res = pd.read_csv(store.res_path)
    cms, cmos, cache = [], [], {}
    for r in res.itertuples(index=False):
        k = cfg_key(r.encoder, r.version, r.pool, r.layer, r.probe, r.seed)
        if k not in cache:
            cache[k] = store.load_pred(k)
        cms.append(cache[k][1][int(r.fold)])
        cmos.append(cache[k][2][int(r.fold)])
    np.save(os.path.join(args.out_dir, "confusion_segment.npy"), np.stack(cms))
    np.save(os.path.join(args.out_dir, "confusion_object.npy"), np.stack(cmos))
    keys = sorted(cache)
    np.save(os.path.join(args.out_dir, "pred_oof.npy"), np.stack([cache[k][0] for k in keys]).astype(np.int8))
    pd.DataFrame([dict(zip(CFG_COLS + ["seed"], k.split("|")), key=k, pred_row=i) for i, k in enumerate(keys)]) \
        .to_csv(os.path.join(args.out_dir, "pred_index.csv"), index=False)
    fold_of = np.full(len(d), -1)
    for f, fr in enumerate(frs):
        fold_of[fr["test"]] = f
    d.assign(test_fold=fold_of)[["emb_row", "clip_id", "name", "material_v2", "y", "test_fold"]] \
        .to_csv(os.path.join(args.out_dir, "rows.csv"), index=False)

    val = res.groupby(CFG_COLS)["val_acc"].mean().rename("val_acc_mean").reset_index()
    fm = res.groupby(CFG_COLS + ["seed"]).agg(fold_acc=("acc", "mean"), fold_f1=("macro_f1", "mean")).reset_index()
    fm = fm.groupby(CFG_COLS).agg(seg_acc_foldmean=("fold_acc", "mean"), macro_f1_foldmean=("fold_f1", "mean"))
    rows, pcm, pcmo, per_obj_all = [], [], [], []
    for cfg, g in res.groupby(CFG_COLS, sort=True):
        seeds = sorted(g["seed"].unique())
        ms = []
        for s in seeds:
            k = cfg_key(*cfg, s)
            m = pooled_metrics(y, names, cache[k][0])
            ms.append(m)
            v = m["votes"].copy()
            for c, val_ in zip(CFG_COLS, cfg):
                v[c] = val_
            v["seed"] = s
            per_obj_all.append(v)
        row = dict(zip(CFG_COLS, cfg))
        row["n_seeds"] = len(seeds)
        for met in ["seg_acc", "macro_f1", "obj_acc", "obj_macro_f1"] + [f"recall_{m}" for m in MATERIALS]:
            vals = np.array([m[met] for m in ms])
            row[met] = float(vals.mean())
            row[met + "_std_seeds"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        row["n_nonconverged"] = int((~g["converged"].astype(bool)).sum())
        rows.append(row)
        pcm.append(np.mean([m["cm"] for m in ms], 0))
        pcmo.append(np.mean([m["cm_obj"] for m in ms], 0))
    s = pd.DataFrame(rows).merge(val, on=CFG_COLS, how="left").merge(fm.reset_index(), on=CFG_COLS, how="left")
    s["val_selected"] = 0
    for _, gg in s.groupby(["encoder", "version", "pool", "probe"]):
        i = gg.sort_values(["val_acc_mean", "layer"], ascending=[False, True]).index[0]
        s.loc[i, "val_selected"] = 1
    order = s.index.values
    s.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    np.save(os.path.join(args.out_dir, "confusion_pooled_segment.npy"), np.stack(pcm)[order])
    np.save(os.path.join(args.out_dir, "confusion_pooled_object.npy"), np.stack(pcmo)[order])

    pa = pd.concat(per_obj_all, ignore_index=True)
    pa["material"] = pa["y"].map(dict(enumerate(MATERIALS)))
    pa["vote_material"] = pa["vote"].map(dict(enumerate(MATERIALS)))
    pa["correct"] = (pa["vote"] == pa["y"]).astype(int)
    fold_by_obj = {o: f for f, fr in enumerate(frs) for o in set(names[fr["test"]])}
    pa["test_fold"] = pa["name"].map(fold_by_obj)
    cols = CFG_COLS + ["seed", "name", "material", "test_fold", "vote_material", "correct", "seg_acc", "n"] + \
        [f"cnt_{m}" for m in MATERIALS]
    pa[cols].to_csv(os.path.join(args.out_dir, "per_object_all.csv"), index=False)

    refs = list(args.ref_encoders)
    single = len(refs) == 1
    pos, boots = [], {}
    for enc_ref in refs:
        po, boot, bcfg, best = _ref_block(enc_ref, s, pa, args, single)
        pos.append(po)
        boots[enc_ref] = boot
        log(f"summary: {len(s)} configs; best {enc_ref} (val) = {bcfg} seg_acc={best['seg_acc']:.4f}", fh)
    if single:
        pos[0].to_csv(os.path.join(args.out_dir, "per_object.csv"), index=False)
        json.dump(boots[refs[0]], open(os.path.join(args.out_dir, "bootstrap.json"), "w"), indent=2)
    else:
        pd.concat(pos, ignore_index=True).to_csv(os.path.join(args.out_dir, "per_object.csv"), index=False)
        json.dump(dict(per_encoder=boots), open(os.path.join(args.out_dir, "bootstrap.json"), "w"), indent=2)
    return s


def _ref_block(enc_ref, s, pa, args, single):
    """per_object (best validation configuration of the reference encoder enc_ref) + object-level bootstrap. Bit-identical to the original script for enc_ref="beats" and single."""
    cand = s[s.encoder == enc_ref].copy()
    if not len(cand):
        raise SystemExit(f"{enc_ref} of --ref_encoders is not in results.csv")
    cand["probe_rank"] = (cand["probe"] != "linear").astype(int)
    best = cand.sort_values(["val_acc_mean", "probe_rank", "layer", "version", "pool"],
                            ascending=[False, True, True, True, True]).iloc[0]
    bcfg = tuple(best[c] for c in CFG_COLS)
    po = pa[(pa[CFG_COLS].apply(tuple, axis=1) == bcfg)].copy()
    po = po.rename(columns={"vote_material": "majority_vote_pred", "seg_acc": "segment_acc"})
    po["misclassified"] = 1 - po["correct"]
    mcol = f"misclf_rate_all_{enc_ref}_cfgs" if single else "misclf_rate_all_enc_cfgs"
    pb = pa[pa.encoder == enc_ref].groupby("name")["correct"].agg(lambda c: float(1 - c.mean()))
    po[mcol] = po["name"].map(pb)
    po = po[CFG_COLS + ["seed", "name", "material", "test_fold", "majority_vote_pred", "segment_acc", "misclassified",
                        mcol] + [f"cnt_{m}" for m in MATERIALS]]
    po = po.sort_values(["seed", "misclassified", "segment_acc"], ascending=[True, False, True])

    boot = {f"best_{enc_ref}_config": dict(zip(CFG_COLS, [str(x) for x in bcfg])), "comparisons": []}

    def obj_acc_vec(cfg):
        g = pa[pa[CFG_COLS].apply(tuple, axis=1) == tuple(cfg)]
        return g.groupby("name")["seg_acc"].mean().sort_index()

    def best_of(enc):
        c = s[s.encoder == enc].copy()
        c["probe_rank"] = (c["probe"] != "linear").astype(int)
        return tuple(c.sort_values(["val_acc_mean", "probe_rank", "layer", "version", "pool"],
                                   ascending=[False, True, True, True, True]).iloc[0][CFG_COLS])

    maj = obj_acc_vec(("majority", "na", "na", 0, "majority"))
    bb = obj_acc_vec(bcfg)
    for enc_b in args.compare_encoders:
        if enc_b != enc_ref and (s.encoder == enc_b).any():
            cb = best_of(enc_b)
            vb = obj_acc_vec(cb)
            boot["comparisons"].append(dict(a=dict(zip(CFG_COLS, map(str, bcfg))), b=dict(zip(CFG_COLS, map(str, cb))),
                                            **bootstrap_diff(bb.values, vb.loc[bb.index].values, args.n_boot, 0)))
    boot["comparisons"].append(dict(a=dict(zip(CFG_COLS, map(str, bcfg))), b="majority",
                                    **bootstrap_diff(bb.values, maj.loc[bb.index].values, args.n_boot, 0)))
    like = []
    for (ver, pool, probe), g in s[s.val_selected == 1].groupby(["version", "pool", "probe"]):
        ga = g[g.encoder == enc_ref]
        gb = g[g.encoder == enc_ref + "_rand"]
        if len(ga) and len(gb):
            ca, cb = tuple(ga.iloc[0][CFG_COLS]), tuple(gb.iloc[0][CFG_COLS])
            va_, vb_ = obj_acc_vec(ca), obj_acc_vec(cb)
            like.append(dict(version=ver, pool=pool, probe=probe, layer_beats=int(ca[3]), layer_rand=int(cb[3]),
                             **{"vs_rand_" + k: v for k, v in
                                bootstrap_diff(va_.values, vb_.loc[va_.index].values, args.n_boot, 0).items()},
                             **{"vs_major_" + k: v for k, v in
                                bootstrap_diff(va_.values, maj.loc[va_.index].values, args.n_boot, 0).items()}))
    boot["like_for_like_val_selected"] = like
    return po, boot, bcfg, best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--emb_dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--splits", default=DEFAULT_SPLITS)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--stage", default="all", choices=["splits", "probes", "summary", "all"])
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    ap.add_argument("--versions", nargs="+", default=VERSIONS)
    ap.add_argument("--pools", nargs="+", default=POOLS)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--probes", nargs="+", default=["majority", "linear", "mlp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="MLP seeds (linear is deterministic, only seed 0 is run)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget_gb", type=float, default=6.0)
    ap.add_argument("--save_heads", default=None, metavar="DIR",
                    help="save the readout heads of every training run (one .pt per (configuration, seed), 5 folds) + DIR/index.csv; nothing is saved if omitted")
    ap.add_argument("--save_probs", default=None, metavar="DIR",
                    help="save out-of-fold 4-class clip probabilities (one .npz per (configuration, seed), float16) + DIR/index.csv")
    ap.add_argument("--ref_encoders", nargs="+", default=["beats"],
                    help="reference encoders of per_object.csv / bootstrap.json in the summary stage (default beats = original behaviour)")
    ap.add_argument("--compare_encoders", nargs="+", default=["beats_rand", "logmel"],
                    help="encoders compared with the best reference configuration in the bootstrap (skipped if not in results.csv)")
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(args.threads)
    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    real_ri = os.path.realpath(os.path.join(ROOT, "outputs", "ri"))
    ro = os.path.realpath(args.out_dir)
    if ro == real_ri or ro.startswith(real_ri + os.sep):
        raise SystemExit("refusing to write into outputs/ri/")
    os.makedirs(args.out_dir, exist_ok=True)
    fh = open(os.path.join(args.out_dir, "exec_log.txt"), "a")
    log(f"START argv={sys.argv[1:] if argv is None else argv} device={args.device}", fh)
    NEW_DEFAULTS = dict(save_heads=None, save_probs=None, ref_encoders=["beats"],
                        compare_encoders=["beats_rand", "logmel"])
    cfg = {k: v for k, v in vars(args).items() if not (k in NEW_DEFAULTS and v == NEW_DEFAULTS[k])}
    json.dump(dict(cfg, started=time.strftime("%Y-%m-%d %H:%M:%S"), C_grid=C_GRID,
                   lbfgs_tol=RD.LBFGS_TOL, lbfgs_max_iter=RD.LBFGS_MAX_ITER, mlp_hidden=RD.MLP_HIDDEN, mlp_lr=RD.MLP_LR,
                   mlp_bs=RD.MLP_BS, mlp_max_epochs=RD.MLP_MAX_EPOCHS, mlp_patience=RD.MLP_PATIENCE,
                   materials=MATERIALS),
              open(os.path.join(args.out_dir, "run_config.json"), "w"), indent=2)

    args.n_manifest = len(pd.read_csv(args.manifest, usecols=["clip_id"]))
    d = load_material_df(args.manifest)
    obj_mat = object_materials(d)
    splits = load_looobj_splits(args.splits)
    recs, ok = check_splits(splits, obj_mat)
    pd.DataFrame(recs).to_csv(os.path.join(args.out_dir, "split_check.csv"), index=False)
    log(f"data: {len(d)} rows, {len(obj_mat)} objects; splits ok={ok}", fh)
    if not ok:
        raise SystemExit("split self-check failed, see split_check.csv")
    if args.stage == "splits":
        return
    frs = fold_rows(d, splits)
    saver = None
    if args.save_heads or args.save_probs:
        saver = Saver(args.save_heads, args.save_probs, args.emb_dir, args.out_dir)
    store = Store(args.out_dir, d, frs, saver=saver)
    t0 = time.time()
    if args.stage in ("probes", "all"):
        stage_probes(args, d, frs, store, fh)
    if args.stage in ("summary", "all"):
        stage_summary(args, d, frs, store, fh)
    if saver is not None:
        log(f"heads/probs index rows: {saver.finalize()}", fh)
    log(f"END stage={args.stage} dt={time.time()-t0:.0f}s", fh)
    fh.close()


if __name__ == "__main__":
    main()
