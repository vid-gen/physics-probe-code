"""Symmetric pairwise readouts for the material-pair probe (plan 1.3 / M4).

Given two mask-pooled object vectors ``f_a`` and ``f_b`` the question is binary:
*same material or not?*  Four **linear** readouts answer it, all built so the
answer is **exactly order-invariant** -- swapping ``a`` and ``b`` never changes a
score (asserted in :mod:`tests.test_material_pair_readout`):

* **R0 zero-shot cosine** -- ``score = cos(f_a, f_b)``; AUROC needs no threshold,
  and a decision threshold is chosen on the *validation* pairs (plan 1.3).
* **R1 logistic regression** -- on the symmetric pair feature
  ``z = [|f_a - f_b|, f_a * f_b]`` (:func:`symmetric_pair_features`), a
  ``StandardScaler + LogisticRegression``; ``C`` in {0.01, 0.1, 1, 10} chosen on
  validation balanced accuracy (plan 1.3).  ``[|Delta|, product]`` is the
  InferSent symmetric half deliberately *without* ``[u, v]`` (M0 protocol note 1:
  ``[u, v]`` would let the probe memorise "material X sits here" = a name lookup
  and inflate S1 while collapsing on held-out materials).
* **R2 linear SVM** -- same ``z``, ``LinearSVC(class_weight="balanced")``, same
  ``C`` grid on validation.
* **R3 learned metric (validation-style)** -- fit ``PCA-whiten(64) -> LDA`` on the
  *training instances* by material label (M0 protocol note 2: whiten before LDA
  because a 6-material fold gives LDA at most 5 noisy dims), project both members
  through ``W`` and score ``cos(W f_a, W f_b)``; threshold on validation.  LDA
  learns a material metric, so it applies to held-out materials natively.

Why the symmetric ``z`` makes "add both (a,b) and (b,a) directions" (plan 1.5) a
no-op: ``|f_a - f_b| = |f_b - f_a|`` and ``f_a * f_b = f_b * f_a`` are identical,
so duplicating rows only rescales the effective ``C`` (LogReg/SVC objectives sum
the per-sample loss), which the validation ``C`` search already sweeps.  We
therefore do not duplicate rows; the order-invariance the augmentation is meant
to enforce is instead *guaranteed by construction* and unit-tested.

Bootstrap unit = **image** (plan 1.3 / 1.6, M0 protocol note 4).  A cross-image
pair touches two images, so a plain row bootstrap under-counts the dependence
(the same image feeds many pairs).  :func:`image_cluster_bootstrap_ci`
implements the dyadic / "pigeonhole" image bootstrap: resample the unique test
images with replacement, and weight each pair by ``mult(image_a) * mult(image_b)``
(a pair enters iff both its images are drawn).  Point estimates are the exact
un-weighted metrics; only the CI resamples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mass_probe.evaluation.metrics import balanced_accuracy, weighted_accuracy

__all__ = [
    "BOOTSTRAP_REPS",
    "BOOTSTRAP_SEED",
    "C_GRID",
    "L2_EPS",
    "PairReadout",
    "cosine_pair_scores",
    "fit_cosine_readout",
    "fit_lda_readout",
    "fit_logistic_readout",
    "fit_readout",
    "fit_svc_readout",
    "image_cluster_bootstrap_ci",
    "l2_normalize",
    "pair_metrics",
    "safe_auroc",
    "select_threshold",
    "symmetric_pair_features",
]

C_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
BOOTSTRAP_SEED: int = 20260909
BOOTSTRAP_REPS: int = 1000
R3_PCA_DIM: int = 64
L2_EPS: float = 1e-8


def _use_gpu() -> bool:
    """E5 device dispatch: ``MASS_PROBE_DEVICE=cuda`` routes R3 / threshold search / bootstrap
    to :mod:`mass_probe.material_pair.readout_gpu`; anything else keeps the original CPU code."""
    import os

    return os.environ.get("MASS_PROBE_DEVICE", "cpu").strip().lower() == "cuda"


def l2_normalize(X: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    """Row-wise L2 normalisation with a numerical floor."""
    X = np.asarray(X, dtype=np.float64)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norm, eps)


def symmetric_pair_features(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """The order-invariant pair feature ``z = [|f_a - f_b|, f_a * f_b]`` (plan 1.3)."""
    fa = np.asarray(fa, dtype=np.float32)
    fb = np.asarray(fb, dtype=np.float32)
    return np.concatenate([np.abs(fa - fb), fa * fb], axis=1)


def cosine_pair_scores(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row pair (symmetric)."""
    na = l2_normalize(fa)
    nb = l2_normalize(fb)
    return np.sum(na * nb, axis=1)


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    """AUROC, returning ``nan`` (not raising) when only one class is present."""
    y_true = np.asarray(y_true)
    if np.unique(y_true[np.asarray(sample_weight, dtype=float) > 0] if sample_weight is not None else y_true).size < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score

    try:
        return float(roc_auc_score(y_true, y_score, sample_weight=sample_weight))
    except ValueError:
        return float("nan")


def select_threshold(y_val: np.ndarray, s_val: np.ndarray) -> Tuple[float, float]:
    """Threshold on ``s_val`` maximising balanced accuracy (plan 1.3, R0/R3).

    Candidates are the midpoints between consecutive sorted unique scores, plus
    a point below the minimum and above the maximum.  Among thresholds with the
    same (maximal) balanced accuracy the **median** candidate is returned, so the
    choice does not sit exactly on a training score.

    Returns ``(threshold, val_balanced_accuracy)``.
    """
    if _use_gpu():
        from mass_probe.material_pair.readout_gpu import select_threshold_fast

        fast = select_threshold_fast(y_val, s_val)
        if fast is not None:
            return fast
    y = np.asarray(y_val).astype(int)
    s = np.asarray(s_val, dtype=np.float64)
    uniq = np.unique(s)
    if uniq.size == 1:
        return float(uniq[0] - 1e-6), balanced_accuracy(y, (s >= uniq[0] - 1e-6).astype(int))
    mids = (uniq[:-1] + uniq[1:]) / 2.0
    cands = np.concatenate([[uniq[0] - 1e-6], mids, [uniq[-1] + 1e-6]])
    baccs = np.array([balanced_accuracy(y, (s >= t).astype(int)) for t in cands], dtype=np.float64)
    best = np.nanmax(baccs)
    tied = np.where(baccs >= best - 1e-12)[0]
    chosen = tied[tied.size // 2]
    return float(cands[chosen]), float(baccs[chosen])


def pair_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    *,
    with_bacc_auroc: bool = True,
) -> Dict[str, float]:
    """Balanced accuracy / AUROC / accuracy / mean-score for one pair set.

    ``with_bacc_auroc=False`` (the ``seen_unseen`` all-negative kind, plan 1.4)
    reports only ``accuracy`` (at the readout's threshold) and ``mean_score``.
    """
    y = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=np.float64)
    pred = np.asarray(pred).astype(int)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if w is not None:
        mean_score = float(np.sum(w * score) / np.sum(w)) if np.sum(w) > 0 else float("nan")
    else:
        mean_score = float(np.mean(score))
    out: Dict[str, float] = {
        "accuracy": float(weighted_accuracy(y, pred, w)),
        "mean_score": mean_score,
    }
    if with_bacc_auroc:
        out["bacc"] = float(balanced_accuracy(y, pred, w))
        out["auroc"] = safe_auroc(y, score, w)
        pos = np.sum(w * y) / np.sum(w) if w is not None else np.mean(y)
        out["positive_rate"] = float(pos)
    else:
        out["bacc"] = float("nan")
        out["auroc"] = float("nan")
        out["positive_rate"] = float(np.mean(y))
    return out


def image_cluster_bootstrap_ci(
    y_true: np.ndarray,
    score: np.ndarray,
    pred: np.ndarray,
    image_a: Sequence[str],
    image_b: Sequence[str],
    *,
    metrics: Sequence[str] = ("bacc", "auroc", "accuracy"),
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Tuple[float, float]]:
    """Dyadic image-cluster bootstrap 95% CI (plan 1.6 / M0 note 4).

    Resample the unique images (union of ``image_a`` and ``image_b``) with
    replacement; a pair's bootstrap weight is ``mult(image_a) * mult(image_b)``
    -- it enters iff both endpoints were drawn.  Returns ``{metric: (lo, hi)}``
    (2.5 / 97.5 percentiles over ``n_reps`` resamples).  The point estimate lives
    in :func:`pair_metrics`; this only produces the interval.
    """
    if _use_gpu():
        from mass_probe.material_pair.readout_gpu import bootstrap_ci_gpu

        return bootstrap_ci_gpu(y_true, score, pred, image_a, image_b, metrics=metrics, n_reps=n_reps, seed=seed)
    y = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=np.float64)
    pred = np.asarray(pred).astype(int)
    images = np.unique(np.concatenate([np.asarray(image_a), np.asarray(image_b)]))
    img_to_int = {im: k for k, im in enumerate(images)}
    ia = np.array([img_to_int[im] for im in image_a], dtype=np.int64)
    ib = np.array([img_to_int[im] for im in image_b], dtype=np.int64)
    n_img = images.size
    rng = np.random.default_rng(seed)

    pos_mask = (y == 1).astype(np.float64)
    neg_mask = (y == 0).astype(np.float64)
    correct = (pred == y).astype(np.float64)
    pos_hit = (pos_mask * (pred == 1)).astype(np.float64)
    neg_hit = (neg_mask * (pred == 0)).astype(np.float64)

    samples: Dict[str, List[float]] = {m: [] for m in metrics}
    for _ in range(n_reps):
        draw = rng.integers(0, n_img, size=n_img)
        mult = np.bincount(draw, minlength=n_img)
        w = (mult[ia] * mult[ib]).astype(np.float64)
        sw = w.sum()
        if sw <= 0:
            for m in metrics:
                samples[m].append(float("nan"))
            continue
        wp = float(np.dot(w, pos_mask))
        wn = float(np.dot(w, neg_mask))
        for m in metrics:
            if m == "bacc":
                if wp <= 0 or wn <= 0:
                    samples[m].append(float("nan"))
                else:
                    r1 = np.dot(w, pos_hit) / wp
                    r0 = np.dot(w, neg_hit) / wn
                    samples[m].append(0.5 * (r0 + r1))
            elif m == "auroc":
                samples[m].append(float("nan") if (wp <= 0 or wn <= 0) else safe_auroc(y, score, w))
            elif m == "accuracy":
                samples[m].append(float(np.dot(w, correct) / sw))
            else:
                raise ValueError(f"unknown bootstrap metric {m!r}")

    out: Dict[str, Tuple[float, float]] = {}
    for m in metrics:
        arr = np.asarray(samples[m], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            out[m] = (float("nan"), float("nan"))
        else:
            lo, hi = np.percentile(finite, [2.5, 97.5])
            out[m] = (float(lo), float(hi))
    return out


@dataclass
class PairReadout:
    """A fitted pairwise readout with a uniform ``score(F, ia, ib)`` interface.

    ``kind`` selects how a score is produced from the instance feature matrix
    ``F`` and two row-index arrays; every kind is symmetric in ``(ia, ib)``.
    ``threshold`` turns a score into a hard prediction (``score >= threshold``).
    """

    name: str
    kind: str
    threshold: float
    C: Optional[float] = None
    val_bacc: float = float("nan")
    val_auroc: float = float("nan")
    n_proj_dim: Optional[int] = None
    pipeline: Any = None
    projector: Any = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def score(self, F: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        """Continuous score for each pair (higher = more likely *same* material)."""
        fa, fb = F[ia], F[ib]
        if self.kind == "cosine":
            return cosine_pair_scores(fa, fb)
        if self.kind == "lda" and self.extra.get("backend") == "cuda":
            return self.projector.score(F, ia, ib)
        if self.kind == "lda":
            pca, lda = self.projector
            pa = lda.transform(pca.transform(l2_normalize(fa)))
            pb = lda.transform(pca.transform(l2_normalize(fb)))
            return cosine_pair_scores(pa, pb)
        z = symmetric_pair_features(fa, fb)
        if self.kind == "logistic":
            return np.asarray(self.pipeline.predict_proba(z)[:, 1], dtype=np.float64)
        if self.kind == "svc":
            return np.asarray(self.pipeline.decision_function(z), dtype=np.float64)
        raise ValueError(f"unknown readout kind {self.kind!r}")

    def predict(self, score: np.ndarray) -> np.ndarray:
        """Hard 0/1 prediction at the readout threshold."""
        return (np.asarray(score, dtype=np.float64) >= self.threshold).astype(int)


def fit_cosine_readout(
    F: np.ndarray, val_ia: np.ndarray, val_ib: np.ndarray, val_y: np.ndarray
) -> PairReadout:
    """R0: cosine scorer with a validation-selected threshold (plan 1.3)."""
    s_val = cosine_pair_scores(F[val_ia], F[val_ib])
    thr, val_bacc = select_threshold(val_y, s_val)
    return PairReadout(
        name="R0",
        kind="cosine",
        threshold=thr,
        val_bacc=val_bacc,
        val_auroc=safe_auroc(val_y, s_val),
    )


def _fit_one_c(build, kind, threshold, z_tr, y_tr, z_val, y_val, C):
    """Fit one ``C`` and score it on validation (used sequentially or via joblib)."""
    pipe = build(C)
    pipe.fit(z_tr, y_tr)
    s_val = pipe.predict_proba(z_val)[:, 1] if kind == "logistic" else pipe.decision_function(z_val)
    pred_val = (np.asarray(s_val) >= threshold).astype(int)
    return {
        "C": float(C), "pipe": pipe,
        "val_bacc": float(balanced_accuracy(y_val, pred_val)),
        "val_auroc": safe_auroc(y_val, s_val),
    }


def _fit_linear(
    build,
    kind: str,
    name: str,
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    threshold: float,
    C_grid: Sequence[float],
    n_jobs: int = 1,
) -> PairReadout:
    """Shared R1/R2 fit: grid ``C`` on validation balanced accuracy.

    ``n_jobs > 1`` fits the (independent) ``C`` candidates in parallel with
    joblib -- used for R2's single-threaded liblinear so the four candidates run
    on four cores without BLAS oversubscription.  The selection is unchanged:
    ties in validation bacc resolve toward the **smaller** ``C`` (stronger
    regularisation; matches ``probes.base``)."""
    y_tr = np.asarray(y_tr).astype(int)
    y_val = np.asarray(y_val).astype(int)
    if n_jobs and n_jobs > 1 and len(C_grid) > 1:
        from joblib import Parallel, delayed

        cands = Parallel(n_jobs=min(n_jobs, len(C_grid)), backend="loky")(
            delayed(_fit_one_c)(build, kind, threshold, z_tr, y_tr, z_val, y_val, C) for C in C_grid
        )
    else:
        cands = [_fit_one_c(build, kind, threshold, z_tr, y_tr, z_val, y_val, C) for C in C_grid]

    best: Optional[Dict[str, Any]] = None
    val_curve: List[Dict[str, float]] = []
    for cand in cands:
        val_curve.append({"C": cand["C"], "val_bacc": cand["val_bacc"]})
        if best is None or cand["val_bacc"] > best["val_bacc"] + 1e-12:
            best = cand
    assert best is not None
    return PairReadout(
        name=name,
        kind=kind,
        threshold=threshold,
        C=best["C"],
        val_bacc=best["val_bacc"],
        val_auroc=best["val_auroc"],
        pipeline=best["pipe"],
        extra={"val_curve": val_curve},
    )


def fit_logistic_readout(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Sequence[float] = C_GRID,
    max_iter: int = 1000,
) -> PairReadout:
    """R1: ``StandardScaler + LogisticRegression`` on ``z`` (plan 1.3)."""
    if _use_gpu():
        from mass_probe.material_pair.readout_gpu import fit_logistic_readout_gpu

        return fit_logistic_readout_gpu(z_tr, y_tr, z_val, y_val, C_grid, max_iter)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def build(C: float):
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("probe", LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", random_state=0)),
            ]
        )

    return _fit_linear(build, "logistic", "R1", z_tr, y_tr, z_val, y_val, 0.5, C_grid)


def fit_svc_readout(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Sequence[float] = C_GRID,
    max_iter: int = 5000,
    n_jobs: int = 4,
) -> PairReadout:
    """R2: ``StandardScaler + LinearSVC(class_weight='balanced')`` on ``z`` (plan 1.3).

    liblinear is single-threaded, so the four ``C`` candidates are fitted in
    parallel (``n_jobs``) for a clean ~4x without oversubscribing BLAS."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    def build(C: float):
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("probe", LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=max_iter, random_state=0)),
            ]
        )

    return _fit_linear(build, "svc", "R2", z_tr, y_tr, z_val, y_val, 0.0, C_grid, n_jobs=n_jobs)


def fit_lda_readout(
    F: np.ndarray,
    train_rows: np.ndarray,
    train_materials: Sequence[str],
    val_ia: np.ndarray,
    val_ib: np.ndarray,
    val_y: np.ndarray,
    pca_dim: int = R3_PCA_DIM,
) -> PairReadout:
    """R3: PCA-whiten(64) -> LDA metric, then cosine + validation threshold (plan 1.3).

    ``train_rows`` are the feature-store rows of the *training instances* of this
    split (leak-free: only images the split uses for training), and
    ``train_materials`` their material labels.  LDA output dim is
    ``min(n_materials - 1, pca_dim)``.
    """
    if _use_gpu():
        from mass_probe.material_pair.readout_gpu import fit_lda_projector

        proj, n_classes, n_pca, n_lda = fit_lda_projector(F, train_rows, train_materials, pca_dim)
        readout = PairReadout(
            name="R3", kind="lda", threshold=0.0, n_proj_dim=n_lda, projector=proj,
            extra={"n_classes": int(n_classes), "n_pca": n_pca, "backend": "cuda", "pca_solver": proj.solver},
        )
        s_val = readout.score(F, val_ia, val_ib)
        thr, val_bacc = select_threshold(val_y, s_val)
        readout.threshold = thr
        readout.val_bacc = val_bacc
        readout.val_auroc = safe_auroc(val_y, s_val)
        return readout
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    Xtr = l2_normalize(F[train_rows])
    mats = np.asarray(list(train_materials))
    n_classes = np.unique(mats).size
    n_pca = int(min(pca_dim, Xtr.shape[1], Xtr.shape[0] - 1))
    pca = PCA(n_components=n_pca, whiten=True, random_state=0).fit(Xtr)
    n_lda = int(min(n_classes - 1, n_pca))
    lda = LinearDiscriminantAnalysis(n_components=n_lda)
    lda.fit(pca.transform(Xtr), mats)

    readout = PairReadout(
        name="R3",
        kind="lda",
        threshold=0.0,
        n_proj_dim=n_lda,
        projector=(pca, lda),
        extra={"n_classes": int(n_classes), "n_pca": n_pca},
    )
    s_val = readout.score(F, val_ia, val_ib)
    thr, val_bacc = select_threshold(val_y, s_val)
    readout.threshold = thr
    readout.val_bacc = val_bacc
    readout.val_auroc = safe_auroc(val_y, s_val)
    return readout


def fit_readout(
    readout: str,
    F: np.ndarray,
    *,
    tr_ia: np.ndarray,
    tr_ib: np.ndarray,
    tr_y: np.ndarray,
    val_ia: np.ndarray,
    val_ib: np.ndarray,
    val_y: np.ndarray,
    train_rows: Optional[np.ndarray] = None,
    train_materials: Optional[Sequence[str]] = None,
    C_grid: Sequence[float] = C_GRID,
) -> PairReadout:
    """Dispatch to the R0/R1/R2/R3 fitter for one (feature, split) (plan M4)."""
    if readout == "R0":
        return fit_cosine_readout(F, val_ia, val_ib, val_y)
    if readout == "R3":
        if train_rows is None or train_materials is None:
            raise ValueError("R3 needs train_rows + train_materials")
        return fit_lda_readout(F, train_rows, train_materials, val_ia, val_ib, val_y)
    z_tr = symmetric_pair_features(F[tr_ia], F[tr_ib])
    z_val = symmetric_pair_features(F[val_ia], F[val_ib])
    if readout == "R1":
        return fit_logistic_readout(z_tr, tr_y, z_val, val_y, C_grid)
    if readout == "R2":
        return fit_svc_readout(z_tr, tr_y, z_val, val_y, C_grid)
    raise ValueError(f"unknown readout {readout!r}")
