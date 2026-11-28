"""Material pairwise readout (protocol v2): pairs / folds / R3 training instances follow v1 scripts/26 (ABO) and
27 (PACO); all readouts run on GPU.

* Pairs: v1 ``prepare_pairs`` (ABO) / ``attach_rows_and_flag`` + ``prepare_split`` + ``subgroup_masks`` (PACO),
  imported as modules (read-only); the only input difference is the drop set:
    - mode="v1": the v1 drop set (valid==False in the vitl16 index; plus the 3 mask-prefix errors for PACO), for
      regression checks;
    - mode="v2": the global drop set material_invalid_union_v2.json (union of instances invalid in any model + data
      defects), the same set of pairs is removed for all models; these instances are also removed from R3 training
      (v1 ABO R3 training did not remove invalid instances; a declared deviation).
* Readouts (all torch fp64, device = cuda):
    - R0 cosine + val threshold;
    - R3 = l2 -> PCA-whiten(64) -> LDA(svd) -> cosine + val threshold; PCA/LDA use the functions in v1 ``readout_gpu``
      that replicate sklearn 1.7 step by step;
    - R1 = [|a-b|, a*b] -> StandardScaler -> L2 logistic regression (v1 ``readout_gpu.fit_logistic_gpu`` exact Newton,
      warm-started sequentially along the C grid), C selected on val bacc (ties -> smaller C), threshold 0.5.
  Threshold selection = v1 ``select_threshold`` (candidates = midpoints of adjacent unique scores, ties -> median).
* Metrics: bacc / accuracy / AUROC (rank formula, ties count half; same as sklearn roc_auc_score) / positive_rate / mean_score.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from mass_probe.evaluation.metrics import balanced_accuracy, weighted_accuracy
from mass_probe.material_pair import readout as RO
from mass_probe.material_pair.readout_gpu import (fit_lda_svd, fit_logistic_gpu, fit_pca_whiten,
                                                  fit_standard_scaler_t, l2_normalize_t, pca_transform,
                                                  select_threshold_fast, standard_scale_t)

from .config import C_GRID, MATERIAL_CANON_INDEX, MATERIAL_PAIRS, R3_PCA_DIM, REPO, SPLITS

_DT = torch.float64
FULL_METRIC_KINDS = ("unseen_unseen", "seen_seen", "na")


def _import_script(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def v1_abo():
    return _import_script("scripts/26_material_pair_run_abo.py", "_v2r_mp26_abo")


def v1_paco():
    return _import_script("scripts/27_material_pair_run_paco.py", "_v2r_mp27_paco")


@dataclass
class PairSet:
    ia: np.ndarray
    ib: np.ndarray
    y: np.ndarray


@dataclass
class TestGroup:
    kind: str
    group: str
    ia: np.ndarray
    ib: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


@dataclass
class SplitData:
    name: str
    train: PairSet
    val: PairSet
    tests: List[TestGroup]
    r3_rows: np.ndarray
    r3_mats: np.ndarray
    n_dropped: int


@dataclass
class MaterialContext:
    ds: str
    mode: str
    canon: pd.DataFrame
    drop_desc: Dict[str, Any]
    splits: Dict[str, SplitData] = field(default_factory=dict)

    def rows_in_use(self) -> np.ndarray:
        """All instance rows used by any pair or by R3 training (for the finiteness check)."""
        parts = []
        for sd in self.splits.values():
            parts += [sd.train.ia, sd.train.ib, sd.val.ia, sd.val.ib, sd.r3_rows]
            parts += [t.ia for t in sd.tests] + [t.ib for t in sd.tests]
        return np.unique(np.concatenate([np.asarray(p, np.int64) for p in parts]))


def load_canon(ds: str, repo: Path = REPO) -> pd.DataFrame:
    canon = pd.read_parquet(repo / MATERIAL_CANON_INDEX[ds]).reset_index(drop=True)
    if not np.array_equal(canon["feature_row"].to_numpy(), np.arange(len(canon))):
        raise RuntimeError(f"{ds}: feature_row of the canonical instance table is not 0..n-1")
    return canon


def build_material_context(ds: str, mode: str = "v2", drop_keys: Optional[Set] = None,
                           repo: Path = REPO) -> MaterialContext:
    """``drop_keys`` (required for mode="v2"): ABO = {image_id}, PACO = {(image_id, ann_id)}."""
    if mode not in ("v1", "v2"):
        raise ValueError(mode)
    if mode == "v2" and drop_keys is None:
        raise ValueError("mode=v2 requires the global drop set drop_keys")
    canon = load_canon(ds, repo)
    pairs = pd.read_parquet(repo / MATERIAL_PAIRS[ds])
    ctx = MaterialContext(ds=ds, mode=mode, canon=canon, drop_desc={})
    if ds == "abo":
        M = v1_abo()
        id2row = {v: i for i, v in enumerate(canon["image_id"])}
        v1_invalid = set(canon.loc[~canon["valid"].to_numpy(bool), "image_id"])
        drop = v1_invalid if mode == "v1" else set(drop_keys)
        unknown = drop - set(id2row)
        if unknown:
            raise KeyError(f"the abo drop set has {len(unknown)} instances not in the canonical table")
        r3_index = canon if mode == "v1" else canon[~canon["image_id"].isin(drop)]
        ctx.drop_desc = {"n_drop_instances": len(drop), "v1_invalid": sorted(v1_invalid)}
        for split in SPLITS:
            tr, va, tests = M.prepare_pairs(pairs, split, id2row, drop)
            groups = []
            for kind, tg in tests.items():
                meta = pd.DataFrame({"pair_id": tg["pair_id"], "image_id_a": tg["img_a"], "image_id_b": tg["img_b"]})
                groups.append(TestGroup(kind, "all", np.asarray(tg["ia"], np.int64), np.asarray(tg["ib"], np.int64),
                                        tg["y"].astype(int), meta))
            rows, mats = M.r3_train_rows(r3_index, split)
            nd = tr["n_dropped"] + va["n_dropped"] + sum(t["n_dropped"] for t in tests.values())
            ctx.splits[split] = SplitData(split, PairSet(np.asarray(tr["ia"], np.int64), np.asarray(tr["ib"], np.int64),
                                                         tr["y"].astype(int)),
                                          PairSet(np.asarray(va["ia"], np.int64), np.asarray(va["ib"], np.int64),
                                                  va["y"].astype(int)),
                                          groups, np.asarray(rows, np.int64), np.asarray(mats), int(nd))
    else:
        M = v1_paco()
        v1_bad, stats = M.bad_instance_keys(canon)
        drop = v1_bad if mode == "v1" else set(map(tuple, drop_keys))
        canon_keys = set(zip(canon["image_id"].tolist(), canon["ann_id"].tolist()))
        unknown = drop - canon_keys
        if unknown:
            raise KeyError(f"the paco drop set has {len(unknown)} instances not in the canonical table")
        flagged, n_drop = M.attach_rows_and_flag(pairs, canon, drop)
        seven = M.mapped_materials(canon)
        ctx.drop_desc = {"n_drop_instances": len(drop), "n_pairs_dropped": int(n_drop), "v1_bad_stats": stats}
        for split in SPLITS:
            S = M.prepare_split(flagged, split)
            te = S["test"]
            groups = []
            for kind, group, mask in M.subgroup_masks(split, te):
                sub = te[mask]
                if len(sub) == 0:
                    continue
                meta = sub[["pair_id", "image_id_a", "image_id_b", "ann_id_a", "ann_id_b", "same_image",
                            "is_part_a", "is_part_b"]].reset_index(drop=True)
                groups.append(TestGroup(kind, group, sub["row_a"].to_numpy(np.int64), sub["row_b"].to_numpy(np.int64),
                                        sub["label"].to_numpy().astype(int), meta))
            rows, mats = M.r3_train_rows(canon, split, drop, seven)
            ctx.splits[split] = SplitData(split, PairSet(S["train"]["ia"].astype(np.int64), S["train"]["ib"].astype(np.int64),
                                                         S["train"]["y"].astype(int)),
                                          PairSet(S["val"]["ia"].astype(np.int64), S["val"]["ib"].astype(np.int64),
                                                  S["val"]["y"].astype(int)),
                                          groups, np.asarray(rows, np.int64), np.asarray(mats), int(S["n_dropped"]))
    return ctx


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney rank formula (ties get the average rank) = sklearn roc_auc_score (trapezoidal). Returns nan for a single class."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(int)
    npos = int((y == 1).sum())
    nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(np.asarray(s, np.float64), method="average")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def pair_metrics(y, s, pred, full: bool) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    out = {"accuracy": float(weighted_accuracy(y, pred)), "mean_score": float(np.mean(s))}
    if full:
        out.update(bacc=float(balanced_accuracy(y, pred)), auroc=auroc(y, s), positive_rate=float(np.mean(y)))
    else:
        out.update(bacc=float("nan"), auroc=float("nan"), positive_rate=float(np.mean(y)))
    return out


def select_threshold(y_val, s_val) -> Tuple[float, float]:
    fast = select_threshold_fast(y_val, s_val)
    if fast is not None:
        return fast
    import os

    prev = os.environ.get("MASS_PROBE_DEVICE")
    os.environ["MASS_PROBE_DEVICE"] = "cpu"
    try:
        return RO.select_threshold(y_val, s_val)
    finally:
        if prev is None:
            os.environ.pop("MASS_PROBE_DEVICE", None)
        else:
            os.environ["MASS_PROBE_DEVICE"] = prev


@dataclass
class Fitted:
    readout: str
    threshold: float
    val_bacc: float
    val_auroc: float
    score: Callable[[np.ndarray, np.ndarray], np.ndarray]
    C: Optional[float] = None
    n_proj_dim: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def predict(self, s: np.ndarray) -> np.ndarray:
        return (np.asarray(s, np.float64) >= self.threshold).astype(int)


def _idx(a, dev) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, np.int64), device=dev)


def _cos_rows(P: torch.Tensor, ia, ib) -> np.ndarray:
    dev = P.device
    return torch.sum(P[_idx(ia, dev)] * P[_idx(ib, dev)], dim=1).cpu().numpy()


def fit_r0(Ft: torch.Tensor, sd: SplitData) -> Fitted:
    Pn = l2_normalize_t(Ft)
    s_val = _cos_rows(Pn, sd.val.ia, sd.val.ib)
    thr, vb = select_threshold(sd.val.y, s_val)
    return Fitted("R0", thr, vb, auroc(sd.val.y, s_val), lambda ia, ib: _cos_rows(Pn, ia, ib))


def fit_r3(Ft: torch.Tensor, sd: SplitData, pca_dim: int = R3_PCA_DIM) -> Fitted:
    dev = Ft.device
    Xtr = l2_normalize_t(Ft[_idx(sd.r3_rows, dev)])
    classes, y_idx = np.unique(np.asarray(list(sd.r3_mats)), return_inverse=True)
    n_classes = int(classes.size)
    n_pca = int(min(pca_dim, Xtr.shape[1], Xtr.shape[0] - 1))
    mean, comps, scale, solver = fit_pca_whiten(Xtr, n_pca, random_state=0)
    Z = pca_transform(Xtr, mean, comps, scale)
    n_lda = int(min(n_classes - 1, n_pca))
    xbar, scal = fit_lda_svd(Z, _idx(y_idx, dev), n_classes, n_lda)
    P = l2_normalize_t((pca_transform(l2_normalize_t(Ft), mean, comps, scale) - xbar) @ scal)
    s_val = _cos_rows(P, sd.val.ia, sd.val.ib)
    thr, vb = select_threshold(sd.val.y, s_val)
    return Fitted("R3", thr, vb, auroc(sd.val.y, s_val), lambda ia, ib: _cos_rows(P, ia, ib), n_proj_dim=n_lda,
                  extra={"n_classes": n_classes, "n_pca": n_pca, "pca_solver": solver, "n_r3_train": int(Xtr.shape[0])})


def _sym(F32: torch.Tensor, ia, ib) -> torch.Tensor:
    dev = F32.device
    a = F32[_idx(ia, dev)]
    b = F32[_idx(ib, dev)]
    return torch.cat([torch.abs(a - b), a * b], dim=1)


def fit_r1(F32: torch.Tensor, sd: SplitData, C_grid: Sequence[float] = C_GRID, chunk: int = 65536) -> Fitted:
    from scipy.special import expit

    z_tr = _sym(F32, sd.train.ia, sd.train.ib)
    mean, scale = fit_standard_scaler_t(z_tr)
    X = standard_scale_t(z_tr, mean, scale)
    del z_tr

    def decision(ia, ib, w, b):
        out = []
        for r0 in range(0, len(ia), chunk):
            Xc = standard_scale_t(_sym(F32, ia[r0:r0 + chunk], ib[r0:r0 + chunk]), mean, scale)
            out.append((Xc @ w + b).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    beta = None
    best = None
    curve = []
    for C in C_grid:
        beta, info = fit_logistic_gpu(X, sd.train.y, float(C), beta)
        w, b = beta[:-1].contiguous(), float(beta[-1])
        s_val = expit(decision(sd.val.ia, sd.val.ib, w, b))
        vb = float(balanced_accuracy(sd.val.y, (s_val >= 0.5).astype(int)))
        curve.append({"C": float(C), "val_bacc": vb, "n_iter": info["n_iter"], "grad_inf": info["grad_inf"],
                      "converged": bool(info["converged"]), "objective": info.get("objective")})
        if best is None or vb > best["val_bacc"] + 1e-12:
            best = {"C": float(C), "val_bacc": vb, "val_auroc": auroc(sd.val.y, s_val), "w": w, "b": b}
    del X
    w, b = best["w"], best["b"]
    return Fitted("R1", 0.5, best["val_bacc"], best["val_auroc"], lambda ia, ib: expit(decision(ia, ib, w, b)),
                  C=best["C"], extra={"val_curve": curve})


FITTERS = {"R0": lambda Ft, F32, sd: fit_r0(Ft, sd), "R3": lambda Ft, F32, sd: fit_r3(Ft, sd),
           "R1": lambda Ft, F32, sd: fit_r1(F32, sd)}


def evaluate_key(F: np.ndarray, ctx: MaterialContext, model: str, key: str, readouts: Sequence[str] = ("R3",),
                 splits: Sequence[str] = SPLITS, keep_predictions: bool = False, device: str = "cuda",
                 check_rows: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """One candidate key: fit on ``splits`` x ``readouts`` (using only train/val) and score the test pairs.

    Returns {"hp": [one entry per (split, readout): val_bacc/threshold/C], "metrics": [one entry per (split, kind, group, readout)],
          "predictions": DataFrame (when keep_predictions; test pairs with group=="all")}."""
    t0 = time.time()
    rows = ctx.rows_in_use() if check_rows is None else check_rows
    if not np.all(np.isfinite(F[rows])):
        bad = rows[~np.all(np.isfinite(F[rows]), axis=1)]
        raise ValueError(f"{model}/{key}: features of {bad.size} used instances contain nan/inf (they should be in the drop set): {bad[:5]}")
    F32 = torch.as_tensor(np.ascontiguousarray(F, dtype=np.float32), device=device)
    Ft = F32.to(_DT)
    hp, mets, preds = [], [], []
    for split in splits:
        sd = ctx.splits[split]
        fold = int(split.split("f")[1]) if split.startswith("S2") else -1
        for ro_name in readouts:
            ro = FITTERS[ro_name](Ft, F32, sd)
            hp.append({"model": model, "key": key, "split_name": split, "readout": ro_name, "C": ro.C,
                       "threshold": ro.threshold, "val_bacc": ro.val_bacc, "val_auroc": ro.val_auroc,
                       "n_proj_dim": ro.n_proj_dim, "n_train_pairs": int(sd.train.y.size),
                       "n_val_pairs": int(sd.val.y.size), "n_r3_train": int(sd.r3_rows.size),
                       "extra": ro.extra})
            for tg in sd.tests:
                s = ro.score(tg.ia, tg.ib)
                pred = ro.predict(s)
                full = tg.kind in FULL_METRIC_KINDS
                m = pair_metrics(tg.y, s, pred, full)
                n_img = int(np.unique(np.concatenate([tg.meta["image_id_a"].to_numpy(),
                                                      tg.meta["image_id_b"].to_numpy()])).size)
                mets.append({"model": model, "key": key, "split_name": split, "fold": fold, "test_kind": tg.kind,
                             "group": tg.group, "readout": ro_name, "C": ro.C, "threshold": ro.threshold,
                             "n_pairs": int(tg.y.size), "n_images": n_img, "n_dropped": sd.n_dropped, **m,
                             "val_bacc": ro.val_bacc, "val_auroc": ro.val_auroc})
                if keep_predictions and tg.group == "all":
                    p = tg.meta.copy()
                    p["label"] = tg.y
                    p["score"] = np.asarray(s, np.float64)
                    p["pred"] = pred
                    p["test_kind"], p["split_name"], p["fold"], p["readout"] = tg.kind, split, fold, ro_name
                    p["model"], p["key"] = model, key
                    preds.append(p)
            del ro
    out = {"hp": hp, "metrics": mets, "seconds": round(time.time() - t0, 2)}
    if keep_predictions:
        out["predictions"] = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    del Ft, F32
    torch.cuda.empty_cache()
    return out


def summarize_key(mets: pd.DataFrame, ds: str, uu_folds: Sequence[int]) -> Dict[str, float]:
    """Summary for the tables (v1 convention): S2uu = mean bacc over the uu folds; S1/S3 = the 'na' 'all' group."""
    def get(split, kind, ro, col="bacc", group="all"):
        q = mets[(mets.split_name == split) & (mets.test_kind == kind) & (mets.group == group) & (mets.readout == ro)]
        return float(q.iloc[0][col]) if len(q) else float("nan")

    out: Dict[str, float] = {}
    for ro in sorted(mets.readout.unique()):
        uu = [get(f"S2_f{k}", "unseen_unseen", ro) for k in uu_folds]
        out[f"S2uu_{ro}_mean"] = float(np.nanmean(uu)) if np.isfinite(uu).any() else float("nan")
        for k, v in zip(uu_folds, uu):
            out[f"S2uu_{ro}_f{k}"] = v
        out[f"S1_{ro}_bacc"] = get("S1", "na", ro)
        out[f"S3_{ro}_bacc"] = get("S3", "na", ro)
        if ds == "paco":
            out[f"S1_same_image_{ro}"] = get("S1", "na", ro, group="same_image")
            out[f"S1_cross_image_{ro}"] = get("S1", "na", ro, group="cross_image")
    out["n_pairs_S2uu"] = int(sum(int(mets[(mets.split_name == f"S2_f{k}") & (mets.test_kind == "unseen_unseen")
                                             & (mets.group == "all")]["n_pairs"].head(1).sum()) for k in uu_folds))
    out["n_pairs_S1"] = int(mets[(mets.split_name == "S1") & (mets.group == "all")]["n_pairs"].head(1).sum())
    out["n_pairs_S3"] = int(mets[(mets.split_name == "S3") & (mets.group == "all")]["n_pairs"].head(1).sum())
    return out
