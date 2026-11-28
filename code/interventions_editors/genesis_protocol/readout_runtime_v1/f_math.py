"""CPU readout math for the camera-transfer readouts.  No video, GPU, file I/O or test-set selection logic.

Scaler, PCA and Ridge replicate probe_math.py formula by formula; what changes is the camera of the data, not the model
capacity.  Independent synthetic tests compare against the original implementation and sklearn reference solutions.
"""
from __future__ import annotations

import warnings
import numpy as np
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def finite_array(value, ndim=None):
    a = np.asarray(value, dtype=np.float64)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"expected ndim {ndim}, got {a.shape}")
    if a.size == 0 or not np.isfinite(a).all():
        raise ValueError("empty arrays or NaN/Inf may not enter a readout")
    return a


def validate_y(y, target):
    y = finite_array(y)
    if target == "direction":
        if y.ndim != 2 or y.shape[1] != 2 or not np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-7, rtol=0):
            raise ValueError("direction labels must be unit (cos,sin) vectors")
    elif y.ndim != 1:
        raise ValueError("non-direction targets must be 1-D labels")
    if target == "future_contact" and not np.isin(y, [0, 1]).all():
        raise ValueError("contact labels must be 0/1")
    return y


def preprocess_fit(x, pca16):
    x = finite_array(x, 2)
    if len(x) < 2:
        raise ValueError("at least two development samples")
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.0
    components = np.empty((0, x.shape[1]), dtype=np.float64)
    if pca16:
        if min(len(x) - 1, x.shape[1]) < 16:
            raise ValueError("a new head of the same capacity must keep all 16 dimensions; capacity is never reduced automatically")
        _, _, vt = np.linalg.svd((x - mean) / scale, full_matrices=False)
        components = vt[:16]
    return {"pp_mean": mean, "pp_scale": scale, "components": components}


def transform(x, head):
    x = finite_array(x, 2)
    if x.shape[1:] != head["pp_mean"].shape:
        raise ValueError("feature dimension does not match the fixed head")
    z = (x - head["pp_mean"]) / head["pp_scale"]
    return z @ head["components"].T if head["components"].size else z


def fit_linear(z, y, alpha, target, calibration):
    z, y = finite_array(z, 2), validate_y(y, target)
    if len(z) != len(y) or alpha not in ALPHAS:
        raise ValueError("row count or alpha does not match the pre-registration")
    if target == "future_contact":
        if len(np.unique(y)) != 2:
            raise ValueError("the contact fit set lacks one class: stop, the budget is not changed")
        max_iter = 3000 if calibration else 2000
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = LogisticRegression(C=1 / alpha, class_weight=None if calibration else "balanced",
                                       solver="lbfgs", tol=1e-8, max_iter=max_iter).fit(z, y)
        if int(model.n_iter_.max()) >= max_iter:
            raise RuntimeError("Logistic did not converge")
        result = {"head_kind": np.array("logistic"), "mean": np.zeros(z.shape[1]),
                  "intercept": model.intercept_.copy(), "weight": model.coef_.T.copy()}
    else:
        mean = z.mean(0)
        u, s, vt = np.linalg.svd(z - mean, full_matrices=False)
        ym = y.mean(0)
        uy = u.T @ (y - ym)
        shrink = s / (s * s + alpha)
        w = vt.T @ (shrink[:, None] * uy if y.ndim == 2 else shrink * uy)
        result = {"head_kind": np.array("ridge"), "mean": mean, "intercept": np.asarray(ym), "weight": w}
    if not all(np.isfinite(result[k]).all() for k in ("mean", "intercept", "weight")):
        raise ValueError("non-finite fit result")
    return result


def predict(x, head):
    z = transform(x, head)
    p = (z - head["mean"]) @ head["weight"] + head["intercept"]
    if str(head["head_kind"]) == "logistic":
        p = expit(p).ravel()
    return finite_array(p)


def loss(y, prediction, target):
    y, p = validate_y(y, target), finite_array(prediction)
    if y.shape != p.shape:
        raise ValueError("prediction and truth shapes differ; broadcasting is forbidden")
    return float(log_loss(y, p, labels=[0, 1])) if target == "future_contact" else float(np.mean((p - y) ** 2))


def calibration_input(prediction, target):
    p = finite_array(prediction)
    if target == "direction":
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("direction calibration needs the original 2-D vectors, not angles or normalised vectors")
        return p
    if p.ndim != 1:
        raise ValueError("old scalar/contact heads must output 1-D predictions")
    if target == "future_contact":
        if ((p < 0) | (p > 1)).any():
            raise ValueError("old contact heads must provide probabilities")
        p = logit(np.clip(p, 1e-6, 1 - 1e-6))
    return p[:, None]


def constant_from_dev(y, target):
    """Constant fitted only on the corresponding development population; direction uses the minimum-angular-error constant."""
    y = validate_y(y, target)
    if target != "direction":
        return np.asarray(y.mean(0))
    angle = np.arctan2(y[:, 1], y[:, 0])
    candidates = np.unique(angle)
    costs = [np.abs(np.angle(np.exp(1j * (angle - a)))).mean() for a in candidates]
    a = candidates[int(np.argmin(costs))]
    return np.array([np.cos(a), np.sin(a)])
