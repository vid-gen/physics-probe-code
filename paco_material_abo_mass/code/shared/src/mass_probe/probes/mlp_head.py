"""Two-hidden-layer MLP read-out head for the ABO exact-mass study.

This is a *new, self-contained* probe used by the plan
``plans/abo_mass_mlp_head_plan.txt``.  It deliberately does **not** touch the
existing :mod:`mass_probe.probes.mlp` (a one-hidden-layer, MSE, no-schedule
ceiling probe) so no earlier result changes; it only adds this module.

The head is exactly the plan-section-1 architecture::

    Linear(D, h) -> GELU -> Dropout(p) -> Linear(h, h) -> GELU -> Dropout(p) -> Linear(h, 1)

with ``h = 0`` collapsing to a bare ``Linear(D, 1)`` linear head (the plan's
optimizer/loss control).  Training is fixed by the plan: AdamW ``lr = 1e-3``
cosine-annealed to ``1e-5``, batch 128, at most 300 epochs, early stopping with
patience 30 on **validation** ``MAE_log2``, L1 loss (an MSE variant is
available for the appendix), gradient clipping at 1.0.

Two invariants are enforced structurally, matching the ridge probe:

* **No test leakage (plan 13.4).** :func:`fit_mlp_head` has no ``X_test`` /
  ``y_test`` parameter, so no test label can reach the early-stopping decision
  or the hyper-parameter grid.  Evaluation is a separate call on the returned
  :class:`~mass_probe.probes.base.FittedProbe`.
* **Reproducibility (plan 13.2).** Weight initialisation is seeded with
  ``torch.manual_seed(seed)`` and mini-batches are drawn from a local
  ``numpy.random.Generator(seed)``; the global ``np.random`` state is never
  touched.  On CPU two runs with the same ``(cfg, data, seed)`` agree exactly.

The "hyper-parameter selected on validation" recorded on the returned probe is
the early-stopping **epoch** (``hyperparameter_name == "epoch"``); the grid over
``(hidden_dim, dropout, weight_decay)`` is searched one level up, in
:mod:`mass_probe.experiments.abo_mass_mlp_head`, on the validation ``MAE_log2``
only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from mass_probe.evaluation.metrics import mae_log2, r2_score_raw, regression_metrics
from mass_probe.probes.base import FittedProbe, as_float32

__all__ = [
    "MlpHeadConfig",
    "TorchMlpHead",
    "fit_mlp_head",
]

ArrayLike = Union[Sequence[float], np.ndarray]

_ACTIVATIONS = ("gelu", "relu", "tanh")
_LOSSES = ("l1", "mse")


@dataclass(frozen=True)
class MlpHeadConfig:
    """Hyper-parameters of one MLP-head fit (plan section 1).

    ``hidden_dim = 0`` builds the linear control head ``Linear(D, 1)``; any
    positive value builds the two-hidden-layer MLP.  ``dropout`` is ignored when
    ``hidden_dim == 0`` (there is no hidden layer to drop).
    """

    hidden_dim: int = 256
    dropout: float = 0.0
    weight_decay: float = 1.0e-4
    learning_rate: float = 1.0e-3
    min_learning_rate: float = 1.0e-5
    batch_size: int = 128
    max_epochs: int = 300
    early_stopping_patience: int = 30
    loss: str = "l1"
    grad_clip: float = 1.0
    activation: str = "gelu"
    device: str = "cpu"
    standardize: bool = True
    min_delta: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.hidden_dim < 0:
            raise ValueError("hidden_dim must be >= 0 (0 == linear head)")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation {self.activation!r}; choose from {_ACTIVATIONS}")
        if self.loss not in _LOSSES:
            raise ValueError(f"unsupported loss {self.loss!r}; choose from {_LOSSES}")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")


class TorchMlpHead:
    """Thin ``predict``-only wrapper so the head fits the :class:`FittedProbe` API."""

    def __init__(self, module: Any, scaler: Any, device: str = "cpu") -> None:
        self.module = module
        self.scaler = scaler
        self.device = device

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict ``log2`` mass for ``X`` (float32, train-fitted scaler applied)."""
        import torch

        features = as_float32(X)
        if self.scaler is not None:
            features = self.scaler.transform(features).astype(np.float32, copy=False)
        self.module.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(features)).to(self.device)
            out = self.module(tensor).reshape(-1)
        return out.detach().cpu().numpy().astype(np.float64)


def _build_module(n_features: int, cfg: MlpHeadConfig, seed: int) -> Any:
    """Build the plan-section-1 head under a deterministic init seed."""
    import torch
    from torch import nn

    activations = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}
    torch.manual_seed(int(seed))
    if cfg.hidden_dim <= 0:
        return nn.Sequential(nn.Linear(n_features, 1))
    act = activations[cfg.activation]
    h = int(cfg.hidden_dim)
    return nn.Sequential(
        nn.Linear(n_features, h),
        act(),
        nn.Dropout(cfg.dropout),
        nn.Linear(h, h),
        act(),
        nn.Dropout(cfg.dropout),
        nn.Linear(h, 1),
    )


def fit_mlp_head(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    cfg: Optional[MlpHeadConfig] = None,
    seed: int = 0,
) -> FittedProbe:
    """Fit one MLP head, early-stopping on validation ``MAE_log2`` (plan section 1).

    Args:
        X_train, y_train: Training features and ``log2`` mass labels.
        X_val, y_val: Validation split; used only to pick the early-stopping
            epoch and (one level up) the grid combo.  Never the test split.
        cfg: :class:`MlpHeadConfig`; defaults to the plan's h=256 combo.
        seed: Controls weight init and mini-batch order.

    Returns:
        A :class:`~mass_probe.probes.base.FittedProbe` whose ``estimator`` is a
        :class:`TorchMlpHead` restored to the best-validation-epoch weights,
        with ``hyperparameter`` = that epoch, the full per-epoch ``val_curve``,
        and train/val metrics.  ``extra`` records ``best_val_mae_log2``,
        ``n_epochs_run`` and the seed.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("fit_mlp_head requires PyTorch; install the `probe` extra") from exc

    cfg = cfg or MlpHeadConfig()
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

    scaler = None
    if cfg.standardize:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(X_train_f)
        X_train_f = scaler.transform(X_train_f).astype(np.float32, copy=False)
        X_val_f = scaler.transform(X_val_f).astype(np.float32, copy=False)

    device = torch.device(cfg.device)
    module = _build_module(X_train_f.shape[1], cfg, seed).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_epochs, eta_min=cfg.min_learning_rate
    )
    loss_fn: Any = nn.L1Loss() if cfg.loss == "l1" else nn.MSELoss()

    train_x = torch.from_numpy(np.ascontiguousarray(X_train_f)).to(device)
    train_y = torch.from_numpy(np.ascontiguousarray(y_train_a.astype(np.float32))).to(device)
    val_x = torch.from_numpy(np.ascontiguousarray(X_val_f)).to(device)

    rng = np.random.default_rng(int(seed))
    n_train = int(train_x.shape[0])
    batch_size = min(int(cfg.batch_size), n_train)

    best_score = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, Any]] = None
    val_curve: List[Dict[str, Any]] = []
    epochs_without_improvement = 0

    for epoch in range(cfg.max_epochs):
        module.train()
        permutation = rng.permutation(n_train)
        loss_sum = torch.zeros((), device=device)
        for start in range(0, n_train, batch_size):
            idx = permutation[start : start + batch_size].astype(np.int64)
            batch = torch.from_numpy(idx).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = module(train_x[batch]).reshape(-1)
            loss = loss_fn(prediction, train_y[batch])
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(module.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()
            loss_sum = loss_sum + loss.detach() * int(batch.numel())
        epoch_loss = float(loss_sum.item())
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        module.eval()
        with torch.no_grad():
            val_pred = module(val_x).reshape(-1).detach().cpu().numpy().astype(np.float64)
        val_mae = mae_log2(y_val_a, val_pred)
        val_curve.append(
            {
                "epoch": int(epoch),
                "lr": current_lr,
                "train_loss": epoch_loss / max(n_train, 1),
                "val_mae_log2": val_mae,
                "val_r2": r2_score_raw(y_val_a, val_pred),
            }
        )

        if val_mae < best_score - cfg.min_delta:
            best_score = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(module.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                break

    if best_state is not None:
        module.load_state_dict(best_state)
    for entry in val_curve:
        entry["selected"] = entry["epoch"] == best_epoch

    estimator = TorchMlpHead(module, scaler, device=cfg.device)
    raw_train = as_float32(X_train)
    raw_val = as_float32(X_val)
    return FittedProbe(
        estimator=estimator,
        hyperparameter=float(best_epoch),
        hyperparameter_name="epoch",
        val_curve=val_curve,
        train_metrics=regression_metrics(y_train_a, estimator.predict(raw_train)),
        val_metrics=regression_metrics(y_val_a, estimator.predict(raw_val)),
        n_train=int(raw_train.shape[0]),
        n_val=int(raw_val.shape[0]),
        n_features=int(raw_train.shape[1]),
        config=cfg,
        selection_source="validation_mae_log2_early_stopping",
        extra={
            "n_epochs_run": len(val_curve),
            "best_val_mae_log2": best_score,
            "seed": int(seed),
            "hidden_dim": int(cfg.hidden_dim),
            "dropout": float(cfg.dropout),
            "weight_decay": float(cfg.weight_decay),
            "loss": cfg.loss,
        },
    )
