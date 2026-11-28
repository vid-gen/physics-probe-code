"""Independent fp64 logistic readout and video-level bootstrap metrics.

Only numpy and torch are required.  CUDA is explicit: unavailable requested
devices raise, rather than silently moving fitting/bootstrap to the CPU.
Each evaluation row represents one video, never an IntPhys quartet.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

_DT = torch.float64


def _binary_arrays(y, scores):
    y = np.asarray(y).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(scores) or not len(y):
        raise ValueError("y and scores must be nonempty arrays of equal length")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("labels must be binary 0/1 and scores must be finite")
    return y.astype(np.int64), scores


def auroc(y, scores) -> float:
    """Binary AUROC with half credit for ties; single-class inputs yield nan."""
    y, scores = _binary_arrays(y, scores)
    npos = int(y.sum())
    nneg = len(y) - npos
    if not npos or not nneg:
        return float("nan")
    _, bins = np.unique(scores, return_inverse=True)
    pos = np.bincount(bins, weights=y)
    neg = np.bincount(bins, weights=1 - y, minlength=len(pos))
    return float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (npos * nneg))


def youden_threshold(y, scores) -> float:
    """First finite descending ROC threshold maximizing TPR-FPR.

    This matches ``roc_curve(drop_intermediate=False)`` followed by the
    reference's first-finite-maximum tie policy. Select using dev labels only.
    """
    y, scores = _binary_arrays(y, scores)
    npos = int(y.sum())
    nneg = len(y) - npos
    if not npos or not nneg:
        raise ValueError("Youden needs two dev classes")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
    tp = np.cumsum(sorted_y)[ends]
    fp = ends + 1 - tp
    j = tp / npos - fp / nneg
    return float(sorted_scores[ends[np.argmax(j)]])


class LogisticModel:
    """StandardScaler + binary L2 logistic, solved with fp64 damped Newton.

    Objective: ``C * sum(logloss) + ||coef||²/2``.  The intercept is
    unpenalized, matching sklearn LogisticRegression's C definition. Public
    coefficients are for standardized inputs; scaler statistics come only
    from fit inputs. Float32 transform rounding matches sklearn StandardScaler.
    """

    def __init__(self, C: float, device: str = "cuda"):
        if not math.isfinite(float(C)) or C <= 0:
            raise ValueError("C must be finite and positive")
        self.C = float(C)
        self.device = str(torch.device(device))

    @staticmethod
    def _matrix(x):
        a = np.asarray(x)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError("x must be a finite 2D feature matrix")
        return a

    def _transform(self, x):
        a = self._matrix(x)
        if a.shape[1] != self._mean.numel():
            raise ValueError("feature dimension differs from fitted model")
        z = torch.as_tensor(np.ascontiguousarray(a), device=self.device).to(_DT)
        dtype = {np.dtype("float16"): torch.float16,
                 np.dtype("float32"): torch.float32}.get(a.dtype, _DT)
        z = (z - self._mean).to(dtype).to(_DT)
        return (z / self._scale).to(dtype).to(_DT)

    @torch.no_grad()
    def fit(self, x_numpy, y):
        x = self._matrix(x_numpy)
        y, _ = _binary_arrays(y, np.zeros(x.shape[0]))
        if x.shape[1] == 0 or np.unique(y).size != 2:
            raise ValueError("fit requires features and both binary classes")
        raw = torch.as_tensor(np.ascontiguousarray(x), device=self.device).to(_DT)
        n, d = raw.shape
        self._mean = raw.sum(0) / n
        centered = raw - self._mean
        correction = centered.sum(0)
        var = ((centered * centered).sum(0) - correction.square() / n) / n
        var = var.clamp_min(0)
        eps = np.finfo(np.float64).eps
        constant = var <= n * eps * var + (n * self._mean * eps).square()
        self._scale = torch.where(constant, torch.ones_like(var), var.sqrt())
        del raw, centered
        design = self._transform(x)
        xa = torch.cat([design, torch.ones((n, 1), dtype=_DT, device=self.device)], 1)
        del design
        yt = torch.as_tensor(y, dtype=_DT, device=self.device)
        reg = torch.ones(d + 1, dtype=_DT, device=self.device)
        reg[-1] = 0
        beta = torch.zeros(d + 1, dtype=_DT, device=self.device)

        def objective(candidate):
            eta = xa @ candidate
            loss = torch.nn.functional.softplus(eta) - yt * eta
            return float(self.C * loss.sum() + 0.5 * (reg * candidate.square()).sum()), eta

        f, eta = objective(beta)
        info: dict[str, Any] = {"n_iter": 0, "n_backtrack": 0,
                                "converged": False, "stop": "max_iter",
                                "solver": "newton-cholesky-fp64"}
        for it in range(101):
            p = torch.sigmoid(eta)
            g = self.C * (xa.T @ (p - yt)) + reg * beta
            info["grad_inf"] = float(g.abs().max()) / (self.C * n)
            if info["grad_inf"] <= 1e-12:
                info.update(converged=True, stop="gtol")
                break
            if it == 100:
                break
            weights = self.C * p * torch.sigmoid(-eta)
            h = torch.diag(reg)
            for start in range(0, n, 8192):
                chunk = xa[start:start + 8192]
                h.addmm_(chunk.T, chunk * weights[start:start + 8192, None])
            cholesky, chol_info = torch.linalg.cholesky_ex(h)
            if int(chol_info):
                jitter = max(1e-12, 1e-12 * float(h.diagonal().mean()))
                cholesky = torch.linalg.cholesky(
                    h + jitter * torch.eye(d + 1, dtype=_DT, device=self.device))
            step = -torch.cholesky_solve(g[:, None], cholesky)[:, 0]
            gd = float(g @ step)
            t = 1.0
            while True:
                f_new, eta_new = objective(beta + t * step)
                if f_new <= f + 1e-4 * t * gd:
                    break
                if t == 1 and -gd <= 1e-12 * max(1.0, abs(f)):
                    break
                t *= 0.5
                info["n_backtrack"] += 1
                if t < 1e-12:
                    info["stop"] = "line_search_failed"
                    break
            if t < 1e-12:
                break
            beta += t * step
            f, eta = f_new, eta_new
            info["n_iter"] = it + 1
        g = self.C * (xa.T @ (torch.sigmoid(eta) - yt)) + reg * beta
        info["grad_inf"] = float(g.abs().max()) / (self.C * n)
        info["objective"] = f
        self._w, self._b = beta[:-1].contiguous(), beta[-1].clone()
        self.coef_ = self._w.cpu().numpy()[None, :].copy()
        self.intercept_ = np.array([float(self._b)])
        self.scaler_mean_ = self._mean.cpu().numpy().copy()
        self.scaler_scale_ = self._scale.cpu().numpy().copy()
        self.classes_ = np.array([0, 1])
        self.n_iter_ = np.array([info["n_iter"]], dtype=np.int64)
        self.solver_info_ = info
        return self

    @torch.no_grad()
    def predict_proba(self, x) -> np.ndarray:
        """One-dimensional positive-class probabilities."""
        if not hasattr(self, "_w"):
            raise RuntimeError("model is not fitted")
        x = self._matrix(x)
        out = []
        for start in range(0, len(x), 8192):
            z = self._transform(x[start:start + 8192])
            out.append(torch.sigmoid(z @ self._w + self._b).cpu().numpy())
        return np.concatenate(out) if out else np.empty(0, dtype=np.float64)

    def state_dict(self) -> dict:
        """CPU numpy state suitable for torch.save or a pickle checkpoint."""
        return {"version": 1, "C": self.C, "coef": self.coef_.copy(),
                "intercept": self.intercept_.copy(),
                "scaler_mean": self.scaler_mean_.copy(),
                "scaler_scale": self.scaler_scale_.copy(),
                "solver_info": dict(self.solver_info_)}

    @classmethod
    def from_state_dict(cls, state, device="cuda"):
        if state.get("version") != 1:
            raise ValueError("unsupported LogisticModel checkpoint version")
        model = cls(state["C"], device=device)
        model.coef_ = np.asarray(state["coef"], dtype=np.float64).copy()
        model.intercept_ = np.asarray(state["intercept"], dtype=np.float64).copy()
        model.scaler_mean_ = np.asarray(state["scaler_mean"], dtype=np.float64).copy()
        model.scaler_scale_ = np.asarray(state["scaler_scale"], dtype=np.float64).copy()
        model._mean = torch.as_tensor(model.scaler_mean_, device=device, dtype=_DT)
        model._scale = torch.as_tensor(model.scaler_scale_, device=device, dtype=_DT)
        model._w = torch.as_tensor(model.coef_[0], device=device, dtype=_DT)
        model._b = torch.as_tensor(model.intercept_[0], device=device, dtype=_DT)
        model.classes_ = np.array([0, 1])
        model.solver_info_ = dict(state["solver_info"])
        model.n_iter_ = np.array([model.solver_info_["n_iter"]], dtype=np.int64)
        return model


def _weighted_auc(weights, y, bins, n_bins):
    """Batched AUROC using score-bin counts, including duplicated draws/ties."""
    pos = weights * y
    neg = weights * (1 - y)
    pb = torch.zeros((len(weights), n_bins), dtype=_DT, device=weights.device)
    nb = torch.zeros_like(pb)
    ix = bins.expand(len(weights), -1)
    pb.scatter_add_(1, ix, pos)
    nb.scatter_add_(1, ix, neg)
    return (pb * (nb.cumsum(1) - 0.5 * nb)).sum(1) / (pos.sum(1) * neg.sum(1))


def _ci(values):
    finite = values[torch.isfinite(values)]
    if not finite.numel():
        return {"lo": float("nan"), "hi": float("nan"), "n_valid": 0}
    q = torch.quantile(finite, torch.tensor([0.025, 0.975], dtype=_DT, device=values.device))
    return {"lo": float(q[0]), "hi": float(q[1]), "n_valid": int(finite.numel())}


@torch.no_grad()
def evaluate(y, scores, class_ids, threshold, *, device="cuda", n_boot=1000,
             seed=20261015) -> dict:
    """Point metrics and 95% percentile CIs from whole-video resampling.

    Draws, weighted reductions, tie-aware AUROC and CI quantiles run on the
    selected torch device in fp64. One draw samples n video rows with
    replacement; every metric shares the same draw. Degenerate metrics are
    nan and excluded separately from each CI (its n_valid reports the count).
    F1 follows sklearn's zero_division=0 convention. Class recall measures
    correctness of the binary prediction, including negative template classes.
    """
    y, scores = _binary_arrays(y, scores)
    class_ids = np.asarray(class_ids).reshape(-1)
    if len(class_ids) != len(y):
        raise ValueError("class_ids must label every video")
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 0:
        raise ValueError("n_boot must be a nonnegative integer")
    if not np.isin(class_ids, class_ids.astype(np.int64)).all():
        raise ValueError("class_ids must be integer identifiers")
    class_ids = class_ids.astype(np.int64)
    dev = torch.device(device)
    yt = torch.as_tensor(y, dtype=_DT, device=dev)
    score_t = torch.as_tensor(scores, dtype=_DT, device=dev)
    pred = (score_t >= threshold).to(_DT)
    _, bins = torch.unique(score_t, sorted=True, return_inverse=True)
    n_bins = int(bins.max()) + 1
    classes = np.unique(class_ids)
    cid = torch.as_tensor(class_ids, device=dev, dtype=torch.long)
    class_masks = [(cid == int(c)).to(_DT) for c in classes]
    matched = (((cid == 38) | (cid == 132) | (cid == 133)) & (yt == 1)) | (
        ((cid == 36) | (cid == 39)) & (yt == 0))
    names = ["balanced_accuracy", "auroc", "f1", "matched_auroc"]
    samples = []
    generator = torch.Generator(device=dev)
    generator.manual_seed(int(seed))
    n = len(y)
    for start in range(0, n_boot + 1, 128):
        batch = min(128, n_boot + 1 - start)
        weights = torch.zeros((batch, n), device=dev, dtype=_DT)
        skip = 1 if start == 0 else 0
        if skip:
            weights[0] = 1
        if batch > skip:
            draws = torch.randint(n, (batch - skip, n), generator=generator, device=dev)
            weights[skip:].scatter_add_(1, draws, torch.ones_like(draws, dtype=_DT))
        pos, neg = weights * yt, weights * (1 - yt)
        tp, tn = (pos * pred).sum(1), (neg * (1 - pred)).sum(1)
        ps, ns = pos.sum(1), neg.sum(1)
        bacc = 0.5 * (tp / ps + tn / ns)
        auc = _weighted_auc(weights, yt, bins, n_bins)
        denom = 2 * tp + ps - tp + ns - tn
        f1 = torch.where(denom > 0, 2 * tp / denom, torch.zeros_like(denom))
        matched_auc = _weighted_auc(weights * matched, yt, bins, n_bins)
        correct = (pred == yt).to(_DT)
        recalls = [(weights * mask * correct).sum(1) / (weights * mask).sum(1)
                   for mask in class_masks]
        samples.append(torch.stack([bacc, auc, f1, matched_auc, *recalls], 1))
    values = torch.cat(samples, 0)
    out = {name: float(values[0, i]) for i, name in enumerate(names)}
    out["per_class_recall"] = {str(c): float(values[0, len(names) + i])
                               for i, c in enumerate(classes)}
    out.update(n_videos=n, n_boot=int(n_boot), seed=int(seed), threshold=float(threshold))
    out["bootstrap_ci"] = {name: _ci(values[1:, i]) for i, name in enumerate(names)}
    out["bootstrap_ci"]["per_class_recall"] = {
        str(c): _ci(values[1:, len(names) + i]) for i, c in enumerate(classes)}
    return out
