#!/usr/bin/env python
"""ri_material_probe.py -- RealImpact stage 3: pairwise same-material probe on BEATs / log-mel features.

RealImpact probe pipeline, step 3: material pair probe.

Data
  manifest  data/manifest_realimpact_full.csv (20400 rows = 34 objects x 600; columns clip_id, name,
            material_v2, in_material_exp, ...). Only in_material_exp == 1 rows are used (28 objects x 600,
            Ceramic 14 / Metal 8 / Plastic 4 / Glass 2; no mic / distance filtering).
  features  <emb_dir>/emb_{beats,beats_rand}_{raw,norm}.npy  (20400, 13, 2, 768) float16,
            axis 1 = layer 0..12, axis 2 = [mean, onset]; audiomae / ast / whisper / qwenomni use the same
            (N, L, 2, D) layout (L, D read from the file; whisper / qwenomni: L=9, D=1280);
            <emb_dir>/emb_logmel_{raw,norm}.npy (20400, D). Row k of a feature file == row k of the manifest.

Splits (object level, split_seed fixed, identical for every encoder / layer / head / seed)
  lomo    4 folds, fold i holds out material MATERIALS[i]: test objects = all objects of that material,
          train+val = all objects of the other materials.
  looobj  5 folds, the 28 objects are dealt round-robin per material (materials in MATERIALS order,
          objects shuffled within material, one running fold counter) -> material-stratified folds; every
          test material also occurs in the training objects of that fold (asserted).
  val     inside train+val of every fold, per material n_val = min(round_half_up(0.25 n), max(n - 2, 0))
          objects (so every material keeps >= 2 training objects whenever it had >= 2; Glass with 2
          objects therefore contributes 0 val objects). Val is used only for early stopping and for
          layer selection (H2 layer, summary best layer).

Pairs (a pair is always two clips of DIFFERENT objects)
  train   re-sampled every epoch: n = min(pairs_per_class, #distinct pos, #distinct neg) positives and
          the same number of negatives. Positives: materials with >= 2 training objects equally
          represented, object pair uniform within the material, clip uniform within object. Negatives:
          uniform over unordered material pairs, object uniform within material, clip uniform within
          object (same rule as the earlier src/probe_pairs.py).
  test    lomo:   pos = held-material object x other held-material object; neg = held-material object x
                  training-material object (all objects of the other 3 materials).
          looobj: all pairs of distinct test-fold objects, label = same material.
          Both: n = min(#pos, #neg, test_pairs_per_class) sampled uniformly WITHOUT replacement from each
          class ("balanced by sampling the smaller class size"), rng fixed per (split, fold) -> identical pairs for all configs.
  val     all pairs of distinct val objects, balanced the same way (val_pairs_per_class), fixed per fold.

Heads (input = chosen layer / pool vector, L2-normalised first)
  H0  cosine of the input (no training)
  H1  Linear(D, 256)
  H2  Linear(D, 512) -> ReLU -> Linear(512, 256)
  H1/H2: z = normalize(f(x)); logit = cos(z_i, z_j) / tau + b, tau = exp(-log_scale) learnable (init 0.1),
  b learnable scalar (does not affect AUROC); BCEWithLogits (same material = 1); Adam lr 1e-3, no weight
  decay; <= max_epochs epochs, early stopping on val AUROC with patience 10; the best-val state is used
  for the single test evaluation.
  H1m / H2m (stage 5A, opt-in via --heads; never run by default): same architecture and init as H1 / H2,
  but trained with the cosine margin loss (y = 1 same material)
      L = mean[ y * max(0, m_pos - cos)^2 + (1 - y) * max(0, cos - m_neg)^2 ],  --m_pos 0.8, --m_neg 0.2
  on c = cos(z_i, z_j) (temperature / bias unused). Same sampler, optimiser, early stopping (val AUROC) and
  test evaluation as H1 / H2. Like H0 / H1 they run on every requested layer (no layer selection).
Metric: AUROC of the (projected) cosine on the test pairs (exact Mann-Whitney with average ranks for ties).
Sweep: encoder x version x pool x layer; H0 and H1 on every layer, H2 only on the H1 layer with the best
       mean VAL AUROC per (encoder, version, pool, split). H0 is deterministic -> written once (seed 0).

Outputs (out_dir, default outputs/ri_probe/material)
  results.csv   encoder,version,pool,layer,head,split,fold,seed,auroc,n_pos,n_neg,epochs,
                + held_material,best_epoch,val_auroc,n_val_pos,n_val_neg,n_train_obj,n_val_obj,n_test_obj,time_s
  summary.csv   per (encoder,version,pool,head,split): layer chosen by mean val AUROC, test AUROC mean
                (over folds and seeds), std over seeds (of the fold-mean) and std over folds; plus the
                oracle (test-best) layer for transparency only.
  summary_by_fold.csv, splits.json, pairs/*.npz, h2_layer_selection.json, run_config.json, run.log
  --dump_scores DIR (optional): DIR/{encoder}_{version}_{pool}_L{layer}_{head}_{split}_f{fold}_s{seed}.npz
                with test_i, test_j (manifest rows), test_y, cosine_score (H0: input cosine; H1/H2: cosine of the
                normalised projections, no temperature / bias), auroc. Without the flag nothing changes.
  --save_heads DIR / --save_scores DIR / --h2_layer N (optional): save every trained head
                (H1/H2 .pt: state_dict + architecture + tau/bias; H0 .json: config only) and per-test-pair scores
                (score float16, i/j manifest rows int32, same int8, fold, seed, auroc) named
                {enc}_{ver}_{split}_{pool}_L{real_layer}_{head}_s{seed}_f{fold}; --h2_layer forces the H2 layer
                (no H1 needed). Without these flags nothing changes.
  --train_eval_pairs_per_class N (optional, default 0 = off): also score a FIXED balanced set of training
                pairs (all pairs of distinct training objects, n = min(#pos, #neg, N) per class, uniform without
                replacement, rng [split_seed, split_code, fold, 779]; saved as pairs/{split}_f{fold}_train.npz)
                and write pair_diag.csv: per run the AUROC, mean / std of the cosine of same- / different-material
                pairs and the fraction of pairs beyond the margins (pos >= m_pos, neg <= m_neg) on the train, val
                and test pair sets (best-val state). With --dump_scores the npz files additionally hold
                train_i/train_j/train_y/train_score and val_i/val_j/val_y/val_score.

Fake / smoke mode (never touches outputs/ri/)
  --fake random   same-structure random features (default 2 layers, 64 dims) -> outputs/ri_probe/fake/random
  --fake cluster  material = Gaussian cluster + object nuisance in a fixed subspace (layer 1 separable,
                  layer 0 random)        -> outputs/ri_probe/fake/cluster
  If the real manifest does not exist, a synthetic manifest with the same columns is written there.

Real run (after stage 2 finished):
  python src/ri_material_probe.py --emb_dir outputs/ri --out_dir outputs/ri_probe/material --device cuda:0
"""
import os
import sys
import csv
import json
import time
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
DEFAULT_MANIFEST = os.path.join(ROOT, "data", "manifest_realimpact_full.csv")
DEFAULT_EMB_DIR = os.path.join(ROOT, "outputs", "ri")
DEFAULT_OUT_DIR = os.path.join(ROOT, "outputs", "ri_probe", "material")
FAKE_ROOT = os.path.join(ROOT, "outputs", "ri_probe", "fake")
PROTECTED_DIR = os.path.join(ROOT, "outputs", "ri")

MATERIALS = ["Ceramic", "Metal", "Plastic", "Glass"]
BEATS_ENCODERS = ("beats", "beats_rand", "audiomae", "ast", "whisper", "qwenomni")
ALL_ENCODERS = ("beats", "beats_rand", "logmel", "audiomae", "ast", "whisper", "qwenomni")
FAKE_BEATS_ENCODERS = ("beats", "beats_rand")
POOLS = ("mean", "onset")
SPLIT_CODE = {"lomo": 0, "looobj": 1}
ALL_HEADS = ("H0", "H1", "H2", "H1m", "H2m")
MARGIN_HEADS = ("H1m", "H2m")
PER_LAYER_HEADS = ("H0", "H1", "H1m", "H2m")
DIAG_COLS = ["encoder", "version", "pool", "layer", "head", "split", "fold", "seed", "held_material",
             "m_pos", "m_neg"] + [f"{p}_{k}" for p in ("train", "val", "test")
                                  for k in ("auroc", "n_pos", "n_neg", "pos_mean", "pos_std", "neg_mean",
                                            "neg_std", "gap", "frac_pos_ge_mpos", "frac_neg_le_mneg")]

RESULT_COLS = ["encoder", "version", "pool", "layer", "head", "split", "fold", "seed", "auroc",
               "n_pos", "n_neg", "epochs",
               "held_material", "best_epoch", "val_auroc", "n_val_pos", "n_val_neg",
               "n_train_obj", "n_val_obj", "n_test_obj", "time_s"]
KEY_COLS = ["encoder", "version", "pool", "layer", "head", "split", "fold", "seed"]


def make_fake_manifest(rows_per_obj=600, n_unknown=6):
    """Synthetic manifest with the columns of data/manifest_realimpact_full.csv.
    28 material objects (Ceramic 14 / Metal 8 / Plastic 4 / Glass 2, in_material_exp=1) + n_unknown
    distance-only objects (in_material_exp=0). rows_per_obj=600 reproduces the (distance, angle, mic) grid."""
    counts = OrderedDict([("Ceramic", 14), ("Metal", 8), ("Plastic", 4), ("Glass", 2)])
    objs = []
    k = 1
    for m, c in counts.items():
        for _ in range(c):
            objs.append((f"{k}_Fake{m}", m, 1))
            k += 1
    for _ in range(n_unknown):
        objs.append((f"{k}_FakeUnknown", "Unknown", 0))
        k += 1
    grid = [(d, a, mic) for d in (0, 333, 666, 1000) for a in range(0, 181, 20) for mic in range(15)]
    rows = []
    for name, m, inexp in objs:
        for r in range(rows_per_obj):
            d, a, mic = grid[r % len(grid)]
            rows.append(dict(clip_id=f"{name}__a{a:03d}_d{d}_m{mic:02d}_r{r}", name=name, material_v2=m,
                             in_material_exp=inexp, hit0_row=r, angle=a, distance_mm=d, mic=mic,
                             peak_raw=1.0, rms_raw_db=0.0))
    return pd.DataFrame(rows)


class MatData:
    """The material-experiment subset of the manifest (in_material_exp == 1).
    `emb_rows` are row indices into the feature files; all other arrays are indexed by position
    0..n-1 inside the subset (rows are grouped by object)."""

    def __init__(self, manifest):
        df = manifest.reset_index(drop=True)
        need = {"name", "material_v2", "in_material_exp"}
        miss = need - set(df.columns)
        if miss:
            raise ValueError(f"manifest misses columns {sorted(miss)}")
        sub = df[df["in_material_exp"].astype(int) == 1].copy()
        sub["emb_row"] = sub.index.values
        bad = sorted(set(sub["material_v2"]) - set(MATERIALS))
        if bad:
            raise ValueError(f"unexpected materials in material experiment: {bad}")
        mat_per_obj = sub.groupby("name")["material_v2"].nunique()
        if (mat_per_obj != 1).any():
            raise ValueError("an object has more than one material label")
        sub = sub.sort_values(["name", "emb_row"], kind="mergesort").reset_index(drop=True)
        self.df = sub
        self.emb_rows = sub["emb_row"].values.astype(np.int64)
        self.objects = sorted(sub["name"].unique())
        self.obj_mat = OrderedDict((o, sub.loc[sub["name"] == o, "material_v2"].iloc[0]) for o in self.objects)
        self.obj_rows = OrderedDict((o, np.flatnonzero(sub["name"].values == o)) for o in self.objects)
        self.mat_id = sub["material_v2"].map({m: i for i, m in enumerate(MATERIALS)}).values.astype(np.int64)
        self.n = len(sub)

    def objs_of(self, material, among=None):
        pool = self.objects if among is None else among
        return [o for o in pool if self.obj_mat[o] == material]


def _round_half_up(x):
    return int(np.floor(x + 0.5))


def choose_val(obj_mat, objs, rng, frac=0.25):
    """Material-stratified validation objects drawn from `objs`."""
    val = []
    for m in MATERIALS:
        om = sorted(o for o in objs if obj_mat[o] == m)
        n = len(om)
        if n == 0:
            continue
        k = min(_round_half_up(frac * n), max(n - 2, 0))
        if k > 0:
            perm = rng.permutation(n)
            val += [om[i] for i in perm[:k]]
    return sorted(val)


def make_splits(obj_mat, split_seed=0, n_folds=5, val_frac=0.25):
    """Return list of split dicts (lomo folds 0..3, looobj folds 0..n_folds-1)."""
    objects = sorted(obj_mat)
    splits = []
    for f, M in enumerate(MATERIALS):
        rng = np.random.default_rng([split_seed, SPLIT_CODE["lomo"], f])
        test = sorted(o for o in objects if obj_mat[o] == M)
        trval = sorted(o for o in objects if obj_mat[o] != M)
        val = choose_val(obj_mat, trval, rng, val_frac)
        train = sorted(set(trval) - set(val))
        splits.append(dict(split="lomo", fold=f, held_material=M, train=train, val=val, test=test))
    rng = np.random.default_rng([split_seed, SPLIT_CODE["looobj"], 999])
    fold_of = {}
    counter = 0
    for m in MATERIALS:
        om = sorted(o for o in objects if obj_mat[o] == m)
        for i in rng.permutation(len(om)):
            fold_of[om[i]] = counter % n_folds
            counter += 1
    for f in range(n_folds):
        rng_v = np.random.default_rng([split_seed, SPLIT_CODE["looobj"], f])
        test = sorted(o for o in objects if fold_of[o] == f)
        trval = sorted(o for o in objects if fold_of[o] != f)
        val = choose_val(obj_mat, trval, rng_v, val_frac)
        train = sorted(set(trval) - set(val))
        splits.append(dict(split="looobj", fold=f, held_material="", train=train, val=val, test=test))
    for s in splits:
        check_split(s, obj_mat)
    return splits


def check_split(s, obj_mat):
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    assert not (tr & va) and not (tr & te) and not (va & te), f"object overlap in {s['split']} f{s['fold']}"
    tr_m = {obj_mat[o] for o in tr}
    te_m = {obj_mat[o] for o in te}
    if s["split"] == "lomo":
        assert te_m == {s["held_material"]}, "LOMO test must be exactly the held material"
        assert s["held_material"] not in tr_m and s["held_material"] not in {obj_mat[o] for o in va}
    else:
        assert te_m <= tr_m, f"looobj f{s['fold']}: test material not seen in training {te_m - tr_m}"


def split_overlap_report(splits, obj_mat):
    """Numbers for SELF_CHECK: per fold |train∩val|, |train∩test|, |val∩test|, materials, sizes."""
    rows = []
    for s in splits:
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        rows.append(dict(
            split=s["split"], fold=s["fold"], held_material=s["held_material"],
            n_train=len(tr), n_val=len(va), n_test=len(te),
            train_x_val=len(tr & va), train_x_test=len(tr & te), val_x_test=len(va & te),
            train_mats="/".join(f"{m}:{sum(obj_mat[o] == m for o in tr)}" for m in MATERIALS),
            val_mats="/".join(f"{m}:{sum(obj_mat[o] == m for o in va)}" for m in MATERIALS),
            test_mats="/".join(f"{m}:{sum(obj_mat[o] == m for o in te)}" for m in MATERIALS),
            test_mats_unseen_in_train=len({obj_mat[o] for o in te} - {obj_mat[o] for o in tr})))
    return pd.DataFrame(rows)


def _blocks_within(data, objs):
    """All unordered pairs of distinct objects in objs -> (pos_blocks, neg_blocks), block=(oa, ob)."""
    objs = sorted(objs)
    pos, neg = [], []
    for a in range(len(objs)):
        for b in range(a + 1, len(objs)):
            (pos if data.obj_mat[objs[a]] == data.obj_mat[objs[b]] else neg).append((objs[a], objs[b]))
    return pos, neg


def _blocks_lomo_test(data, held_objs, other_objs):
    held_objs, other_objs = sorted(held_objs), sorted(other_objs)
    pos = [(held_objs[a], held_objs[b]) for a in range(len(held_objs)) for b in range(a + 1, len(held_objs))]
    neg = [(h, o) for h in held_objs for o in other_objs]
    return pos, neg


def _n_pairs(data, blocks):
    return int(sum(len(data.obj_rows[a]) * len(data.obj_rows[b]) for a, b in blocks))


def _sample_blocks(data, blocks, n, rng):
    """Sample n distinct clip pairs uniformly without replacement from the union of object-pair blocks."""
    sizes = np.array([len(data.obj_rows[a]) * len(data.obj_rows[b]) for a, b in blocks], dtype=np.int64)
    total = int(sizes.sum())
    if n >= total:
        lin = np.arange(total, dtype=np.int64)
    else:
        lin = np.sort(rng.choice(total, size=n, replace=False)).astype(np.int64)
    cum = np.concatenate([[0], np.cumsum(sizes)])
    blk = np.searchsorted(cum, lin, side="right") - 1
    within = lin - cum[blk]
    nb = np.array([len(data.obj_rows[b]) for _, b in blocks], dtype=np.int64)[blk]
    ia, ib = within // nb, within % nb
    I = np.empty(len(lin), dtype=np.int64)
    J = np.empty(len(lin), dtype=np.int64)
    for k, (a, b) in enumerate(blocks):
        sel = blk == k
        if sel.any():
            I[sel] = data.obj_rows[a][ia[sel]]
            J[sel] = data.obj_rows[b][ib[sel]]
    return I, J


def balanced_eval_pairs(data, pos_blocks, neg_blocks, cap, rng):
    P, N = _n_pairs(data, pos_blocks), _n_pairs(data, neg_blocks)
    n = min(P, N) if cap is None or cap <= 0 else min(P, N, int(cap))
    if n == 0:
        raise ValueError(f"no balanced pairs possible (#pos={P}, #neg={N})")
    Ip, Jp = _sample_blocks(data, pos_blocks, n, rng)
    In, Jn = _sample_blocks(data, neg_blocks, n, rng)
    I = np.concatenate([Ip, In])
    J = np.concatenate([Jp, Jn])
    y = np.concatenate([np.ones(n, np.int64), np.zeros(n, np.int64)])
    return dict(i=I, j=J, y=y, n_pos=n, n_neg=n, n_pos_all=P, n_neg_all=N)


def eval_pairs_for_split(data, s, test_cap, val_cap, split_seed=0):
    code = SPLIT_CODE[s["split"]]
    if s["split"] == "lomo":
        other = sorted(set(s["train"]) | set(s["val"]))
        tp, tn = _blocks_lomo_test(data, s["test"], other)
    else:
        tp, tn = _blocks_within(data, s["test"])
    test = balanced_eval_pairs(data, tp, tn, test_cap, np.random.default_rng([split_seed, code, s["fold"], 777]))
    vp, vn = _blocks_within(data, s["val"])
    val = balanced_eval_pairs(data, vp, vn, val_cap, np.random.default_rng([split_seed, code, s["fold"], 778]))
    return test, val


def train_eval_pairs(data, s, cap, split_seed=0):
    """Fixed balanced diagnostic pair set over the TRAINING objects of one fold (all pairs of distinct
    training objects, label = same material), n = min(#pos, #neg, cap) per class."""
    tp, tn = _blocks_within(data, s["train"])
    rng = np.random.default_rng([split_seed, SPLIT_CODE[s["split"]], s["fold"], 779])
    return balanced_eval_pairs(data, tp, tn, cap, rng)


class TrainPairSampler:
    """Per-epoch balanced pair sampler over the training objects of one fold."""

    def __init__(self, data, train_objs, pairs_per_class):
        self.data = data
        self.by_mat = OrderedDict()
        for m in MATERIALS:
            om = sorted(o for o in train_objs if data.obj_mat[o] == m)
            if om:
                self.by_mat[m] = om
        self.pos_mats = [m for m, om in self.by_mat.items() if len(om) >= 2]
        mats = list(self.by_mat)
        self.neg_cats = [(mats[a], mats[b]) for a in range(len(mats)) for b in range(a + 1, len(mats))]
        if not self.pos_mats or not self.neg_cats:
            raise ValueError(f"training objects cannot form both pair classes: {dict(self.by_mat)}")
        pos_blocks, neg_blocks = _blocks_within(data, train_objs)
        self.n_pos_all = _n_pairs(data, pos_blocks)
        self.n_neg_all = _n_pairs(data, neg_blocks)
        self.n = int(min(pairs_per_class, self.n_pos_all, self.n_neg_all))
        self._tab = {}
        for m, om in self.by_mat.items():
            rows = [data.obj_rows[o] for o in om]
            self._tab[m] = (np.concatenate(rows), np.cumsum([0] + [len(r) for r in rows])[:-1],
                            np.array([len(r) for r in rows]))

    @staticmethod
    def _split_even(n, k):
        per = np.full(k, n // k, dtype=np.int64)
        per[: n - per.sum()] += 1
        return per

    def _rows(self, m, obj_idx, rng):
        flat, start, cnt = self._tab[m]
        return flat[start[obj_idx] + (rng.random(len(obj_idx)) * cnt[obj_idx]).astype(np.int64)]

    def sample(self, rng):
        I, J, Y = [], [], []
        for m, k in zip(self.pos_mats, self._split_even(self.n, len(self.pos_mats))):
            no = len(self.by_mat[m])
            a = rng.integers(0, no, k)
            b = (a + rng.integers(1, no, k)) % no
            I.append(self._rows(m, a, rng))
            J.append(self._rows(m, b, rng))
            Y.append(np.ones(k, np.int64))
        for (m1, m2), k in zip(self.neg_cats, self._split_even(self.n, len(self.neg_cats))):
            a = rng.integers(0, len(self.by_mat[m1]), k)
            b = rng.integers(0, len(self.by_mat[m2]), k)
            I.append(self._rows(m1, a, rng))
            J.append(self._rows(m2, b, rng))
            Y.append(np.zeros(k, np.int64))
        I, J, Y = np.concatenate(I), np.concatenate(J), np.concatenate(Y)
        p = rng.permutation(len(Y))
        return I[p], J[p], Y[p]


def auroc_torch(scores, y):
    """Exact AUROC (Mann-Whitney U, average ranks for ties). scores: 1-D tensor, y: 1-D {0,1} tensor."""
    import torch
    s = scores.detach().double().flatten()
    y = y.flatten().to(s.device)
    n_pos = int((y == 1).sum())
    n_neg = int(y.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ss, order = torch.sort(s)
    _, inv, cnt = torch.unique_consecutive(ss, return_inverse=True, return_counts=True)
    cum = torch.cumsum(cnt, 0).double()
    avg_rank = cum - (cnt.double() - 1.0) / 2.0
    ranks = avg_rank[inv]
    r_pos = ranks[y[order] == 1].sum().item()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pair_cos(Z, I, J, chunk=262144):
    import torch
    out = []
    for a in range(0, len(I), chunk):
        i = I[a:a + chunk]
        j = J[a:a + chunk]
        out.append((Z[i] * Z[j]).sum(-1))
    return torch.cat(out)


def make_head(kind, d_in, seed, d_out=256, d_hid=512, tau0=0.1):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            if kind in ("H1", "H1m"):
                self.f = nn.Linear(d_in, d_out)
            elif kind in ("H2", "H2m"):
                self.f = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_out))
            else:
                raise ValueError(kind)
            self.log_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / tau0))))
            self.bias = nn.Parameter(torch.tensor(0.0))

        def embed(self, x):
            return torch.nn.functional.normalize(self.f(x), dim=-1, eps=1e-12)

        def logits(self, xi, xj):
            c = (self.embed(xi) * self.embed(xj)).sum(-1)
            return c * self.log_scale.exp() + self.bias

    return Head()


def l2norm_np(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def margin_loss(cos, y, m_pos=0.8, m_neg=0.2):
    """Cosine margin loss (stage 5A): mean[ y*relu(m_pos - cos)^2 + (1-y)*relu(cos - m_neg)^2 ].
    Zero for same-material pairs with cos >= m_pos and different-material pairs with cos <= m_neg."""
    import torch
    y = y.to(cos.dtype)
    lp = torch.clamp(m_pos - cos, min=0.0) ** 2
    ln = torch.clamp(cos - m_neg, min=0.0) ** 2
    return (y * lp + (1.0 - y) * ln).mean()


def train_head(kind, X, sampler, val, seed, cfg, device):
    """Train H1/H2 (BCE) or H1m/H2m (cosine margin loss) on normalised features X (torch tensor on device).
    Returns (model, info)."""
    import torch
    model = make_head(kind, X.shape[1], seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    if kind in MARGIN_HEADS:
        m_pos, m_neg = float(cfg.get("m_pos", 0.8)), float(cfg.get("m_neg", 0.2))

        def lossf_pairs(xi, xj, y):
            return margin_loss((model.embed(xi) * model.embed(xj)).sum(-1), y, m_pos, m_neg)
    else:
        lossf = torch.nn.BCEWithLogitsLoss()

        def lossf_pairs(xi, xj, y):
            return lossf(model.logits(xi, xj), y)
    rng = np.random.default_rng([seed, 4242])
    vI = torch.as_tensor(val["i"], device=device)
    vJ = torch.as_tensor(val["j"], device=device)
    vY = torch.as_tensor(val["y"], device=device)
    best, best_ep, best_state, wait, ep = -1.0, 0, None, 0, 0
    bs = cfg["batch_size"]
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        I, J, Y = sampler.sample(rng)
        I = torch.as_tensor(I, device=device)
        J = torch.as_tensor(J, device=device)
        Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
        for a in range(0, len(Y), bs):
            opt.zero_grad(set_to_none=True)
            loss = lossf_pairs(X[I[a:a + bs]], X[J[a:a + bs]], Y[a:a + bs])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = auroc_torch(pair_cos(model.embed(X), vI, vJ), vY)
        if v > best:
            best, best_ep, wait = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(epochs=ep, best_epoch=best_ep, val_auroc=best)


def eval_cos_auroc(Z, pairs, device):
    import torch
    I = torch.as_tensor(pairs["i"], device=device)
    J = torch.as_tensor(pairs["j"], device=device)
    Y = torch.as_tensor(pairs["y"], device=device)
    return auroc_torch(pair_cos(Z, I, J), Y)


def pair_scores_np(Z, pairs, device):
    """Cosine score of every test pair (Z rows L2-normalised) -> (scores float32 np, AUROC)."""
    import torch
    pi = torch.as_tensor(pairs["i"], device=device)
    pj = torch.as_tensor(pairs["j"], device=device)
    py = torch.as_tensor(pairs["y"], device=device)
    sc = pair_cos(Z, pi, pj)
    return sc.float().cpu().numpy(), auroc_torch(sc, py)


def dump_scores_npz(path, data, pairs, scores, auroc, meta, extra=None):
    """Save test_i/test_j (manifest row indices, same convention as pairs/*.npz), test_y, cosine_score,
    auroc and the run keys. H0: cosine of the L2-normalised input; H1/H2: cosine of the L2-normalised
    projections (no temperature / bias). extra (optional): additional named arrays (train/val scores)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, test_i=data.emb_rows[pairs["i"]], test_j=data.emb_rows[pairs["j"]],
             test_y=np.asarray(pairs["y"]), cosine_score=scores, auroc=np.float64(auroc),
             **{k: np.asarray(v) for k, v in meta.items()}, **(extra or {}))


def pair_set_stats(scores, y, m_pos, m_neg):
    """Separation statistics of one scored pair set (scores float np, y {0,1})."""
    import torch
    y = np.asarray(y)
    sp, sn = scores[y == 1].astype(np.float64), scores[y == 0].astype(np.float64)
    return dict(auroc=auroc_torch(torch.as_tensor(scores), torch.as_tensor(y)), n_pos=len(sp), n_neg=len(sn),
                pos_mean=sp.mean(), pos_std=sp.std(), neg_mean=sn.mean(), neg_std=sn.std(),
                gap=sp.mean() - sn.mean(), frac_pos_ge_mpos=float((sp >= m_pos).mean()),
                frac_neg_le_mneg=float((sn <= m_neg).mean()))


def save_head_file(path, kind, model, info, auroc, meta, cfg):
    """(--save_heads): H1/H2 -> .pt with state_dict + architecture / temperature + run keys;
    H0 (no trainable weights) -> .json with the configuration only."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rec = dict(meta, head=kind, auroc=float(auroc), val_auroc=float(info["val_auroc"]),
               best_epoch=int(info["best_epoch"]), epochs=int(info["epochs"]),
               input_transform="row L2-normalise (float32) of the chosen layer/pool vector")
    if model is None:
        rec.update(readout="cosine of the L2-normalised input (no trainable weights)")
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)
        return
    import torch
    sd = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    arch = dict(kind=kind, d_in=int(model.f.in_features if kind in ("H1", "H1m") else model.f[0].in_features),
                d_out=256, d_hid=(512 if kind in ("H2", "H2m") else None), tau0=0.1,
                desc=("Linear(d_in,256)" if kind in ("H1", "H1m") else "Linear(d_in,512)-ReLU-Linear(512,256)")
                + "; z=normalize(f(x)); logit=cos(z_i,z_j)*exp(log_scale)+bias; score=cos(z_i,z_j)")
    rec.update(arch=arch, tau=float(torch.exp(-sd["log_scale"]).item()), bias=float(sd["bias"].item()),
               train_cfg={k: cfg[k] for k in ("lr", "max_epochs", "patience", "batch_size", "pairs_per_class")})
    torch.save(dict(state_dict=sd, meta=rec), path)


def save_score_file(path, data, pairs, scores, auroc, meta):
    """(--save_scores): per-test-pair cosine score float16, manifest rows int32, same-material int8."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, score=np.asarray(scores, dtype=np.float16),
             i=data.emb_rows[pairs["i"]].astype(np.int32), j=data.emb_rows[pairs["j"]].astype(np.int32),
             same=np.asarray(pairs["y"]).astype(np.int8), fold=np.int32(meta["fold"]), seed=np.int32(meta["seed"]),
             auroc=np.float64(auroc), **{k: np.asarray(v) for k, v in meta.items() if k not in ("fold", "seed")})


def run_one(kind, X, s, ev, data, seed, cfg, device, dump_path=None, diag_pairs=None,
            head_path=None, score_path=None, save_meta=None):
    """One (head, split-fold, seed) evaluation on feature tensor X (normalised). Returns result dict.
    dump_path (optional): also save the per-test-pair cosine scores to this .npz (see dump_scores_npz).
    diag_pairs (optional): fixed training pair set (train_eval_pairs); then the result dict gets a 'diag'
    entry with pair_set_stats on train / val / test pairs and the dump also holds train / val scores.
    head_path / score_path (optional): save the trained head (save_head_file) / test-pair scores
    (save_score_file); save_meta = run keys written into both."""
    import torch
    t0 = time.time()
    test, val = ev
    sc = None
    extra, diag = None, None
    model = None
    want_sc = dump_path is not None or diag_pairs is not None or score_path is not None
    if kind == "H0":
        with torch.no_grad():
            v = eval_cos_auroc(X, val, device)
            if not want_sc:
                a = eval_cos_auroc(X, test, device)
            else:
                sc, a = pair_scores_np(X, test, device)
        info = dict(epochs=0, best_epoch=0, val_auroc=v)
        Z = X
    else:
        sampler = TrainPairSampler(data, s["train"], cfg["pairs_per_class"])
        model, info = train_head(kind, X, sampler, val, seed, cfg, device)
        with torch.no_grad():
            Z = model.embed(X)
            if not want_sc:
                a = eval_cos_auroc(Z, test, device)
            else:
                sc, a = pair_scores_np(Z, test, device)
    if diag_pairs is not None:
        m_pos, m_neg = float(cfg.get("m_pos", 0.8)), float(cfg.get("m_neg", 0.2))
        with torch.no_grad():
            tr_sc, _ = pair_scores_np(Z, diag_pairs, device)
            va_sc, _ = pair_scores_np(Z, val, device)
        diag = dict(m_pos=m_pos, m_neg=m_neg)
        for name, scs, pr in (("train", tr_sc, diag_pairs), ("val", va_sc, val), ("test", sc, test)):
            for k, v_ in pair_set_stats(scs, pr["y"], m_pos, m_neg).items():
                diag[f"{name}_{k}"] = v_
        extra = dict(train_i=data.emb_rows[diag_pairs["i"]], train_j=data.emb_rows[diag_pairs["j"]],
                     train_y=np.asarray(diag_pairs["y"]), train_score=tr_sc,
                     val_i=data.emb_rows[val["i"]], val_j=data.emb_rows[val["j"]],
                     val_y=np.asarray(val["y"]), val_score=va_sc)
    if dump_path is not None:
        dump_scores_npz(dump_path, data, test, sc, a,
                        dict(head=kind, split=s["split"], fold=s["fold"], seed=seed,
                             held_material=s["held_material"], val_auroc=info["val_auroc"],
                             best_epoch=info["best_epoch"]), extra=extra)
    if head_path is not None:
        save_head_file(head_path, kind, model, info, a,
                       dict(save_meta or {}, fold=s["fold"], seed=seed, held_material=s["held_material"]), cfg)
    if score_path is not None:
        save_score_file(score_path, data, test, sc, a,
                        dict(save_meta or {}, head=kind, fold=s["fold"], seed=seed, held_material=s["held_material"],
                             val_auroc=info["val_auroc"]))
    out = dict(head=kind, split=s["split"], fold=s["fold"], seed=seed, auroc=a,
               n_pos=test["n_pos"], n_neg=test["n_neg"], epochs=info["epochs"],
               held_material=s["held_material"], best_epoch=info["best_epoch"], val_auroc=info["val_auroc"],
               n_val_pos=val["n_pos"], n_val_neg=val["n_neg"], n_train_obj=len(s["train"]),
               n_val_obj=len(s["val"]), n_test_obj=len(s["test"]), time_s=round(time.time() - t0, 3))
    if diag is not None:
        out["diag"] = diag
    return out


def feature_path(emb_dir, enc, ver):
    return os.path.join(emb_dir, f"emb_{enc}_{ver}.npy")


def load_feature_block(path, emb_rows, n_manifest):
    arr = np.load(path, mmap_mode="r")
    if arr.shape[0] != n_manifest:
        raise ValueError(f"{path}: {arr.shape[0]} rows != manifest {n_manifest}")
    return np.asarray(arr[emb_rows])


def iter_feature_sets(block, enc, layers_arg):
    """Yield (pool, layer, X[n, D]) for one encoder/version block."""
    if enc in BEATS_ENCODERS:
        if block.ndim != 4 or block.shape[2] != 2:
            raise ValueError(f"expected (N, L, 2, D) for {enc}, got {block.shape}")
        L = block.shape[1]
        layers = list(range(L)) if layers_arg == "all" else [int(x) for x in layers_arg.split(",")]
        for p, pool in enumerate(POOLS):
            for layer in layers:
                if not 0 <= layer < L:
                    raise ValueError(f"layer {layer} out of range 0..{L - 1}")
                yield pool, layer, block[:, layer, p, :]
    else:
        if block.ndim != 2:
            raise ValueError(f"expected (N, D) for {enc}, got {block.shape}")
        yield "na", 0, block


def fake_features(manifest, kind, n_layers=2, dim=64, logmel_dim=32, seed=0, nuis_scale=2.0):
    """Return dict name->array with the stage-2 file structure (rows == manifest rows).
    kind='random': i.i.d. N(0,1).
    kind='cluster': x = c_material (dims nuis..D) + nuis_scale * u_object (fixed nuisance dims 0..nuis-1)
      + 0.3 * noise, nuis = D // 4, c / u / noise ~ N(0, I) (nuis_scale 2 -> H0 ~0.93, H1 ~1.0 on LOO-obj).
      beats layer 1 = cluster, layer 0 = random; beats_rand = random; logmel = cluster."""
    rng = np.random.default_rng([seed, 0 if kind == "random" else 1])
    N = len(manifest)
    names = manifest["name"].values
    mats = manifest["material_v2"].values

    def cluster(d):
        nuis = d // 4
        cen = {m: np.concatenate([np.zeros(nuis), rng.standard_normal(d - nuis)])
               for m in sorted(set(mats))}
        off = {o: np.concatenate([nuis_scale * rng.standard_normal(nuis), np.zeros(d - nuis)])
               for o in sorted(set(names))}
        X = np.stack([cen[m] for m in mats]) + np.stack([off[o] for o in names])
        return (X + 0.3 * rng.standard_normal((N, d))).astype(np.float32)

    out = {}
    for enc in FAKE_BEATS_ENCODERS:
        for ver in ("raw", "norm"):
            a = rng.standard_normal((N, n_layers, 2, dim)).astype(np.float32)
            if kind == "cluster" and enc == "beats":
                for p in range(2):
                    a[:, n_layers - 1, p, :] = cluster(dim)
            out[f"emb_{enc}_{ver}"] = a.astype(np.float16)
    for ver in ("raw", "norm"):
        out[f"emb_logmel_{ver}"] = (cluster(logmel_dim) if kind == "cluster"
                                    else rng.standard_normal((N, logmel_dim)).astype(np.float32))
    return out


def _inside(path, parent):
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return path == parent or path.startswith(parent + os.sep)


def append_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in RESULT_COLS})
        f.flush()


def append_diag(path, key, diag):
    """Append one pair_diag.csv row (only written with --train_eval_pairs_per_class > 0)."""
    new = not os.path.exists(path)
    row = dict(zip(["encoder", "version", "pool", "layer", "head", "split", "fold", "seed", "held_material"], key))
    row.update(diag)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DIAG_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in DIAG_COLS})
        f.flush()


def done_keys(path):
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path, keep_default_na=False)
    return {tuple(str(v) for v in r) for r in df[KEY_COLS].itertuples(index=False)}


def _key(enc, ver, pool, layer, head, split, fold, seed):
    return tuple(str(v) for v in (enc, ver, pool, layer, head, split, fold, seed))


def select_h1_layer(results_csv, enc, ver, pool, split):
    """H1 layer with the best mean VAL AUROC (over folds and seeds). Ties -> smallest layer."""
    df = pd.read_csv(results_csv, keep_default_na=False)
    d = df[(df["encoder"] == enc) & (df["version"] == ver) & (df["pool"] == pool) & (df["head"] == "H1")
           & (df["split"] == split)]
    if d.empty:
        return None, None
    g = d.groupby("layer")["val_auroc"].mean()
    best = g.max()
    layer = int(min(g.index[g == best]))
    return layer, g.to_dict()


def summarize(results_csv, out_dir):
    df = pd.read_csv(results_csv, keep_default_na=False)
    gcols = ["encoder", "version", "pool", "head", "split"]
    rows, fold_rows = [], []
    for key, d in df.groupby(gcols):
        per_layer = []
        for layer, dl in d.groupby("layer"):
            seed_means = dl.groupby("seed")["auroc"].mean()
            fold_means = dl.groupby("fold")["auroc"].mean()
            per_layer.append(dict(layer=int(layer), val=dl["val_auroc"].mean(), test=dl["auroc"].mean(),
                                  std_seed=float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
                                  std_fold=float(fold_means.std(ddof=1)) if len(fold_means) > 1 else 0.0,
                                  n_seeds=len(seed_means), n_folds=len(fold_means), n_runs=len(dl)))
        pl = pd.DataFrame(per_layer)
        sel = pl.sort_values(["val", "layer"], ascending=[False, True]).iloc[0]
        orc = pl.sort_values(["test", "layer"], ascending=[False, True]).iloc[0]
        rows.append(dict(zip(gcols, key), best_layer=int(sel["layer"]), auroc_mean=sel["test"],
                         auroc_std_seed=sel["std_seed"], auroc_std_fold=sel["std_fold"], val_auroc_mean=sel["val"],
                         n_folds=int(sel["n_folds"]), n_seeds=int(sel["n_seeds"]), n_runs=int(sel["n_runs"]),
                         n_layers=len(pl), oracle_layer=int(orc["layer"]), oracle_auroc_mean=orc["test"]))
        dsel = d[d["layer"] == int(sel["layer"])]
        for fold, df_ in dsel.groupby("fold"):
            fold_rows.append(dict(zip(gcols, key), layer=int(sel["layer"]), fold=int(fold),
                                  held_material=df_["held_material"].iloc[0],
                                  auroc_mean=df_["auroc"].mean(),
                                  auroc_std_seed=float(df_["auroc"].std(ddof=1)) if len(df_) > 1 else 0.0,
                                  n_seeds=len(df_), n_pos=int(df_["n_pos"].iloc[0]), n_neg=int(df_["n_neg"].iloc[0])))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(out_dir, "summary_by_fold.csv"), index=False)
    return pd.DataFrame(rows)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--emb_dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--out_dir", default=None, help=f"default {DEFAULT_OUT_DIR} (fake: {FAKE_ROOT}/<kind>/material)")
    ap.add_argument("--encoders", default="beats,beats_rand,logmel")
    ap.add_argument("--versions", default="raw,norm")
    ap.add_argument("--pools", default="mean,onset", help="BEATs pools to run (logmel has none)")
    ap.add_argument("--layers", default="all", help="'all' or comma list (BEATs only)")
    ap.add_argument("--heads", default="H0,H1,H2", help="subset of H0,H1,H2,H1m,H2m (H1m/H2m: margin loss)")
    ap.add_argument("--splits", default="lomo,looobj")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.25)
    ap.add_argument("--pairs_per_class", type=int, default=200000, help="train pairs per class per epoch (cap)")
    ap.add_argument("--test_pairs_per_class", type=int, default=200000, help="cap on balanced test pairs per class")
    ap.add_argument("--val_pairs_per_class", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fake", choices=["random", "cluster"], default=None)
    ap.add_argument("--fake_layers", type=int, default=2)
    ap.add_argument("--fake_dim", type=int, default=64)
    ap.add_argument("--fake_logmel_dim", type=int, default=32)
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--dump_scores", default=None, metavar="DIR",
                    help="also save per-test-pair cosine scores to "
                         "DIR/{encoder}_{version}_{pool}_L{layer}_{head}_{split}_f{fold}_s{seed}.npz")
    ap.add_argument("--m_pos", type=float, default=0.8, help="H1m/H2m margin for same-material pairs")
    ap.add_argument("--m_neg", type=float, default=0.2, help="H1m/H2m margin for different-material pairs")
    ap.add_argument("--train_eval_pairs_per_class", type=int, default=0,
                    help="> 0: score a fixed balanced training-pair set of this size per class and write "
                         "pair_diag.csv (train/val/test separation); 0 = off")
    ap.add_argument("--save_heads", default=None, metavar="DIR",
                    help="save every trained head (H1/H2: .pt state_dict + architecture/temperature; H0: .json "
                         "config only) as DIR/{enc}_{ver}_{split}_{pool}_L{real_layer}_{head}_s{seed}_f{fold}.pt|.json")
    ap.add_argument("--save_scores", default=None, metavar="DIR",
                    help="save per-test-pair cosine scores (float16) + manifest rows i/j (int32) + same (int8) + "
                         "fold + seed as DIR/{enc}_{ver}_{split}_{pool}_L{real_layer}_{head}_s{seed}_f{fold}.npz")
    ap.add_argument("--h2_layer", type=int, default=None,
                    help="run H2 on this stored layer instead of the H1-best-by-val layer (re-running a chosen "
                         "configuration without H1 results)")
    return ap.parse_args(argv)


def real_layer_of(emb_dir, enc, layer):
    """Stored layer index -> real encoder layer (emb_{enc}_layer_map.json when present, else identity)."""
    p = os.path.join(emb_dir, f"emb_{enc}_layer_map.json")
    if os.path.exists(p):
        with open(p) as f:
            return int(json.load(f)[str(int(layer))])
    return int(layer)


def save_paths_for(args, enc, ver, pool, layer, head, split, fold, seed):
    """(head_path, score_path, meta) for --save_heads / --save_scores (None when unused)."""
    if args.save_heads is None and args.save_scores is None:
        return None, None, None
    rl = real_layer_of(args.emb_dir, enc, layer)
    stem = f"{enc}_{ver}_{split}_{pool}_L{rl}_{head}_s{seed}_f{fold}"
    hp = None if args.save_heads is None else os.path.join(args.save_heads, stem + (".json" if head == "H0" else ".pt"))
    sp = None if args.save_scores is None else os.path.join(args.save_scores, stem + ".npz")
    meta = dict(encoder=enc, version=ver, pool=pool, layer_stored=int(layer), layer_real=rl, split=split)
    return hp, sp, meta


def dump_path_for(dump_dir, enc, ver, pool, layer, head, split, fold, seed):
    if dump_dir is None:
        return None
    return os.path.join(dump_dir, f"{enc}_{ver}_{pool}_L{layer}_{head}_{split}_f{fold}_s{seed}.npz")


def main(argv=None):
    args = parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    manifest_path = args.manifest
    if args.fake:
        fake_dir = os.path.join(FAKE_ROOT, args.fake)
        args.emb_dir = fake_dir
        out_dir = args.out_dir or os.path.join(fake_dir, "material")
    else:
        out_dir = args.out_dir or DEFAULT_OUT_DIR
    if _inside(out_dir, PROTECTED_DIR):
        raise SystemExit(f"refusing to write into {PROTECTED_DIR}: {out_dir}")
    if args.fake and _inside(args.emb_dir, PROTECTED_DIR):
        raise SystemExit("fake data must not live in outputs/ri/")
    if args.dump_scores is not None and _inside(args.dump_scores, PROTECTED_DIR):
        raise SystemExit(f"refusing to write into {PROTECTED_DIR}: {args.dump_scores}")
    for _d in (args.save_heads, args.save_scores):
        if _d is not None and _inside(_d, PROTECTED_DIR):
            raise SystemExit(f"refusing to write into {PROTECTED_DIR}: {_d}")
    os.makedirs(out_dir, exist_ok=True)
    results_csv = os.path.join(out_dir, "results.csv")
    if args.summarize_only:
        print(summarize(results_csv, out_dir).to_string())
        return

    import logging
    log = logging.getLogger("ri_material_probe")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out_dir, "run.log"))):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False

    if args.fake:
        os.makedirs(args.emb_dir, exist_ok=True)
        if not os.path.exists(manifest_path):
            manifest_path = os.path.join(args.emb_dir, "manifest_fake.csv")
            make_fake_manifest().to_csv(manifest_path, index=False)
            log.info(f"real manifest missing -> synthetic manifest {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    data = MatData(manifest)
    log.info(f"manifest {manifest_path}: {len(manifest)} rows; material subset {data.n} rows, "
             f"{len(data.objects)} objects "
             + str({m: len(data.objs_of(m)) for m in MATERIALS}))

    encoders = [e for e in args.encoders.split(",") if e]
    versions = [v for v in args.versions.split(",") if v]
    pools = [p for p in args.pools.split(",") if p]
    heads = [h for h in args.heads.split(",") if h]
    split_names = [s for s in args.splits.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    assert set(encoders) <= set(ALL_ENCODERS) and set(pools) <= set(POOLS)
    assert set(heads) <= set(ALL_HEADS) and set(split_names) <= set(SPLIT_CODE)
    if "H2" in heads and "H1" not in heads and not os.path.exists(results_csv) and args.h2_layer is None:
        raise SystemExit("H2 needs H1 results to choose its layer")

    if args.fake:
        feats = fake_features(manifest, args.fake, args.fake_layers, args.fake_dim, args.fake_logmel_dim)
        for k, a in feats.items():
            np.save(os.path.join(args.emb_dir, k + ".npy"), a)
            log.info(f"fake {k}.npy {a.shape} {a.dtype} -> {args.emb_dir}")
        del feats

    cfg = dict(lr=args.lr, max_epochs=args.max_epochs, patience=args.patience, batch_size=args.batch_size,
               pairs_per_class=args.pairs_per_class, m_pos=args.m_pos, m_neg=args.m_neg)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        cfg_dump = dict(vars(args))
        if cfg_dump.get("dump_scores") is None:
            cfg_dump.pop("dump_scores", None)
        if not set(heads) & set(MARGIN_HEADS):
            cfg_dump.pop("m_pos", None)
            cfg_dump.pop("m_neg", None)
        if not cfg_dump.get("train_eval_pairs_per_class"):
            cfg_dump.pop("train_eval_pairs_per_class", None)
        for _k in ("save_heads", "save_scores", "h2_layer"):
            if cfg_dump.get(_k) is None:
                cfg_dump.pop(_k, None)
        json.dump(dict(cfg_dump, out_dir=out_dir, manifest_used=manifest_path, device_used=device,
                       started=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)

    splits = [s for s in make_splits(data.obj_mat, args.split_seed, args.n_folds, args.val_frac)
              if s["split"] in split_names]
    with open(os.path.join(out_dir, "splits.json"), "w") as f:
        json.dump(splits, f, indent=1)
    split_overlap_report(splits, data.obj_mat).to_csv(os.path.join(out_dir, "split_check.csv"), index=False)
    os.makedirs(os.path.join(out_dir, "pairs"), exist_ok=True)
    evs = {}
    diag_pairs = {}
    diag_csv = os.path.join(out_dir, "pair_diag.csv")
    for s in splits:
        test, val = eval_pairs_for_split(data, s, args.test_pairs_per_class, args.val_pairs_per_class, args.split_seed)
        evs[(s["split"], s["fold"])] = (test, val)
        np.savez(os.path.join(out_dir, "pairs", f"{s['split']}_f{s['fold']}.npz"),
                 test_i=data.emb_rows[test["i"]], test_j=data.emb_rows[test["j"]], test_y=test["y"],
                 val_i=data.emb_rows[val["i"]], val_j=data.emb_rows[val["j"]], val_y=val["y"])
        if args.train_eval_pairs_per_class > 0:
            trp = train_eval_pairs(data, s, args.train_eval_pairs_per_class, args.split_seed)
            diag_pairs[(s["split"], s["fold"])] = trp
            np.savez(os.path.join(out_dir, "pairs", f"{s['split']}_f{s['fold']}_train.npz"),
                     train_i=data.emb_rows[trp["i"]], train_j=data.emb_rows[trp["j"]], train_y=trp["y"])
            log.info(f"{s['split']} f{s['fold']} diag train pairs {trp['n_pos']}+{trp['n_neg']} "
                     f"(all {trp['n_pos_all']}/{trp['n_neg_all']})")
        log.info(f"{s['split']} f{s['fold']} {s['held_material'] or ''} train/val/test obj "
                 f"{len(s['train'])}/{len(s['val'])}/{len(s['test'])}; test pairs {test['n_pos']}+{test['n_neg']} "
                 f"(all {test['n_pos_all']}/{test['n_neg_all']}); val pairs {val['n_pos']}+{val['n_neg']}")

    done = done_keys(results_csv)
    h2_sel = {}
    t_all = time.time()
    for enc in encoders:
        for ver in versions:
            path = feature_path(args.emb_dir, enc, ver)
            t0 = time.time()
            block = load_feature_block(path, data.emb_rows, len(manifest))
            log.info(f"loaded {path} -> {block.shape} {block.dtype} in {time.time() - t0:.1f}s")
            if not np.isfinite(block).all():
                raise ValueError(f"non-finite values in {path}")
            cache = {}
            for pool, layer, Xnp in iter_feature_sets(block, enc, args.layers):
                if enc in BEATS_ENCODERS and pool not in pools:
                    continue
                X = torch.as_tensor(l2norm_np(Xnp), device=device)
                cache[(pool, layer)] = Xnp
                for s in splits:
                    ev = evs[(s["split"], s["fold"])]
                    for head in [h for h in heads if h in PER_LAYER_HEADS]:
                        for seed in ([0] if head == "H0" else seeds):
                            k = _key(enc, ver, pool, layer, head, s["split"], s["fold"], seed)
                            if k in done:
                                continue
                            hp, sp, sm = save_paths_for(args, enc, ver, pool, layer, head, s["split"], s["fold"], seed)
                            r = run_one(head, X, s, ev, data, seed, cfg, device,
                                        dump_path=dump_path_for(args.dump_scores, enc, ver, pool, layer, head,
                                                                s["split"], s["fold"], seed),
                                        diag_pairs=diag_pairs.get((s["split"], s["fold"])),
                                        head_path=hp, score_path=sp, save_meta=sm)
                            r.update(encoder=enc, version=ver, pool=pool, layer=layer)
                            append_rows(results_csv, [r])
                            if "diag" in r:
                                append_diag(diag_csv, (enc, ver, pool, layer, head, s["split"], s["fold"], seed,
                                                       s["held_material"]), r["diag"])
                            done.add(k)
                            log.info(f"{enc}/{ver}/{pool}/L{layer} {head} {s['split']} f{s['fold']} s{seed} "
                                     f"auroc={r['auroc']:.4f} val={r['val_auroc']:.4f} ep={r['epochs']} "
                                     f"({r['time_s']:.1f}s)")
                del X
            if "H2" in heads:
                for pool in ([p for p in pools] if enc in BEATS_ENCODERS else ["na"]):
                    for sname in split_names:
                        if args.h2_layer is not None:
                            layer, curve = int(args.h2_layer), "override --h2_layer"
                        else:
                            layer, curve = select_h1_layer(results_csv, enc, ver, pool, sname)
                        if layer is None:
                            log.info(f"H2 skipped {enc}/{ver}/{pool}/{sname}: no H1 results")
                            continue
                        h2_sel[f"{enc}/{ver}/{pool}/{sname}"] = dict(layer=layer, h1_val_by_layer=curve)
                        X = torch.as_tensor(l2norm_np(cache[(pool, layer)]), device=device)
                        for s in [s for s in splits if s["split"] == sname]:
                            for seed in seeds:
                                k = _key(enc, ver, pool, layer, "H2", sname, s["fold"], seed)
                                if k in done:
                                    continue
                                hp, sp, sm = save_paths_for(args, enc, ver, pool, layer, "H2", sname, s["fold"], seed)
                                r = run_one("H2", X, s, evs[(sname, s["fold"])], data, seed, cfg, device,
                                            dump_path=dump_path_for(args.dump_scores, enc, ver, pool, layer,
                                                                    "H2", sname, s["fold"], seed),
                                            diag_pairs=diag_pairs.get((sname, s["fold"])),
                                            head_path=hp, score_path=sp, save_meta=sm)
                                r.update(encoder=enc, version=ver, pool=pool, layer=layer)
                                append_rows(results_csv, [r])
                                if "diag" in r:
                                    append_diag(diag_csv, (enc, ver, pool, layer, "H2", sname, s["fold"], seed,
                                                           s["held_material"]), r["diag"])
                                done.add(k)
                                log.info(f"{enc}/{ver}/{pool}/L{layer} H2 {sname} f{s['fold']} s{seed} "
                                         f"auroc={r['auroc']:.4f} val={r['val_auroc']:.4f} ep={r['epochs']} "
                                         f"({r['time_s']:.1f}s)")
                        del X
                with open(os.path.join(out_dir, "h2_layer_selection.json"), "w") as f:
                    json.dump(h2_sel, f, indent=1)
            del block, cache
    summ = summarize(results_csv, out_dir)
    log.info(f"done in {time.time() - t_all:.1f}s; summary:\n{summ.to_string()}")


if __name__ == "__main__":
    main()
