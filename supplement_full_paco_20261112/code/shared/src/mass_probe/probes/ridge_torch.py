"""GPU (torch, float64) backend for :func:`mass_probe.probes.ridge.fit_ridge_probe`.

Opt-in only: used when ``MASS_PROBE_DEVICE`` (or ``device=``) is not ``"cpu"``;
the default code path of ``fit_ridge_probe`` is the original sklearn pipeline.

Same protocol as the sklearn path (plan 8.1): features upcast to float32
(``as_float32``) exactly as before, then on ``device`` in float64:

* ``StandardScaler`` on train only: ``mean`` and population std (ddof=0); a
  feature whose std is below ``10 * eps`` gets scale 1 (sklearn
  ``_handle_zeros_in_scale``);
* ``Ridge(fit_intercept=True)``: y is centred on the train mean, the
  intercept is ``mean(y_train)`` (the scaled train features have zero mean), and
  the coefficients are the **exact** minimiser of
  ``||yc - Z w||^2 + alpha ||w||^2``, i.e. ``(Z'Z + alpha I)^-1 Z' yc``,
  computed for all alphas at once from one thin SVD ``Z = U S V'``:
  ``w_alpha = V diag(s / (s^2 + alpha)) U' yc``;
* alpha chosen on validation MAE_log2 with the same
  :func:`~mass_probe.probes.base.select_hyperparameter` call (ties -> larger).

Note: the sklearn path uses ``solver="lsqr"`` with sklearn's default
``tol=1e-4``, which stops before the exact minimiser; this backend therefore
matches sklearn's exact solvers (``"svd"``/``"cholesky"``) to ~1e-10, not the
early-stopped lsqr iterate (see diffusion_encoder/logs/e3/gpu_vs_sklearn.md).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np

from mass_probe.evaluation.metrics import mae_log2, r2_score_raw, regression_metrics
from mass_probe.probes.base import FittedProbe, as_float32, select_hyperparameter

__all__ = ["TorchRidgeModel", "fit_ridge_probe_torch", "resolve_device"]

ENV_VAR = "MASS_PROBE_DEVICE"


def resolve_device(device: Optional[str] = None) -> str:
    """``device`` if given, else ``$MASS_PROBE_DEVICE``, else ``"cpu"`` (= sklearn path)."""
    return str(device or os.environ.get(ENV_VAR, "") or "cpu")


class TorchRidgeModel:
    """Fitted scaler + ridge (float64), ``predict(np.ndarray) -> np.ndarray[float64]``."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float, alpha: float,
                 device: str) -> None:
        self.mean_ = mean
        self.scale_ = scale
        self.coef_ = coef
        self.intercept_ = float(intercept)
        self.alpha = float(alpha)
        self.device = device

    def predict(self, X) -> np.ndarray:
        import torch

        Xt = torch.as_tensor(as_float32(X), device=self.device).to(torch.float64)
        mean = torch.as_tensor(self.mean_, device=self.device)
        scale = torch.as_tensor(self.scale_, device=self.device)
        coef = torch.as_tensor(self.coef_, device=self.device)
        return (((Xt - mean) / scale) @ coef + self.intercept_).cpu().numpy()


def fit_ridge_probe_torch(X_train, y_train, X_val, y_val, cfg=None, device: Optional[str] = None) -> FittedProbe:
    """Drop-in equivalent of ``fit_ridge_probe`` (exact ridge, float64, on ``device``)."""
    import torch

    from mass_probe.probes.ridge import RidgeProbeConfig

    cfg = cfg or RidgeProbeConfig()
    dev = resolve_device(device)
    if not (cfg.fit_intercept and cfg.with_mean and cfg.with_std):
        raise NotImplementedError("torch ridge backend implements the default plan-8.1 pipeline only")
    X_train_f = as_float32(X_train)
    X_val_f = as_float32(X_val)
    y_train_a = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_val_a = np.asarray(y_val, dtype=np.float64).reshape(-1)
    if X_train_f.shape[0] != y_train_a.size:
        raise ValueError(f"X_train has {X_train_f.shape[0]} rows but y_train has {y_train_a.size}")
    if X_val_f.shape[0] != y_val_a.size:
        raise ValueError(f"X_val has {X_val_f.shape[0]} rows but y_val has {y_val_a.size}")
    if X_train_f.shape[1] != X_val_f.shape[1]:
        raise ValueError(f"train/val feature dimension mismatch: {X_train_f.shape[1]} vs {X_val_f.shape[1]}")

    f64 = torch.float64
    Xtr = torch.as_tensor(X_train_f, device=dev).to(f64)
    Xva = torch.as_tensor(X_val_f, device=dev).to(f64)
    mean = Xtr.mean(0)
    scale = Xtr.var(0, unbiased=False).sqrt()
    scale = torch.where(scale < 10 * np.finfo(np.float64).eps, torch.ones_like(scale), scale)
    Ztr = (Xtr - mean) / scale
    Zva = (Xva - mean) / scale
    ytr = torch.as_tensor(y_train_a, device=dev)
    y_mean = ytr.mean()
    U, S, Vh = torch.linalg.svd(Ztr, full_matrices=False)
    Uty = U.T @ (ytr - y_mean)
    alphas = torch.as_tensor(np.asarray(cfg.alphas, dtype=np.float64), device=dev)
    filt = S[:, None] / (S[:, None] ** 2 + alphas[None, :])
    W = Vh.T @ (filt * Uty[:, None])
    pred_tr = (Ztr @ W + y_mean).cpu().numpy()
    pred_va = (Zva @ W + y_mean).cpu().numpy()

    val_curve: List[Dict[str, Any]] = []
    for j, alpha in enumerate(cfg.alphas):
        val_curve.append({
            "alpha": float(alpha),
            "val_mae_log2": mae_log2(y_val_a, pred_va[:, j]),
            "val_r2": r2_score_raw(y_val_a, pred_va[:, j]),
            "train_mae_log2": mae_log2(y_train_a, pred_tr[:, j]),
            "train_r2": r2_score_raw(y_train_a, pred_tr[:, j]),
        })
    index, alpha = select_hyperparameter(
        params=[e["alpha"] for e in val_curve], scores=[e["val_mae_log2"] for e in val_curve],
        rel_tol=cfg.rel_tol, prefer="larger",
    )
    for position, entry in enumerate(val_curve):
        entry["selected"] = position == index
    model = TorchRidgeModel(mean.cpu().numpy(), scale.cpu().numpy(), W[:, index].cpu().numpy(),
                            float(y_mean.item()), float(alpha), dev)
    return FittedProbe(
        estimator=model,
        hyperparameter=float(alpha),
        hyperparameter_name="alpha",
        val_curve=val_curve,
        train_metrics=regression_metrics(y_train_a, pred_tr[:, index]),
        val_metrics=regression_metrics(y_val_a, pred_va[:, index]),
        n_train=int(X_train_f.shape[0]),
        n_val=int(X_val_f.shape[0]),
        n_features=int(X_train_f.shape[1]),
        config=cfg,
        selection_source="validation_mae_log2",
    )
