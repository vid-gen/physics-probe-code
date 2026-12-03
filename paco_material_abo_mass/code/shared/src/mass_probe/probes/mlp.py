"""Secondary non-linear ceiling: a one-hidden-layer MLP probe (plan 8.3).

The MLP answers exactly one question:

    Does the representation contain mass information that a linear probe
    cannot read out, but a shallow non-linear model can?

**Usage rules, quoted from plan 8.3 -- they are not optional:**

* it may only be run **after** the ridge main results are complete;
* the MLP result must never be reported on its own;
* it must be paired with a shuffled-label MLP control
  (:func:`mass_probe.probes.ridge.shuffled_label_control` accepts
  :func:`fit_mlp_probe` as its ``fit_fn``);
* model capacity and training-set size must match the ridge comparison exactly.

The interface mirrors the ridge probe: ``fit_mlp_probe(X_train, y_train, X_val,
y_val, cfg) -> FittedProbe``, evaluated by
:func:`mass_probe.probes.ridge.evaluate_probe`.  The "hyper-parameter selected
on validation" is the early-stopping **epoch**, chosen on ``val_mae_log2`` --
never on test (plan 13.4).

This module is a skeleton in the sense that it is sized for a CPU sanity run
and a modest feature matrix; it is correct and reproducible, but it has not
been tuned for the full 24-layer x 13-time sweep.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from mass_probe.evaluation.metrics import mae_log2, r2_score_raw, regression_metrics
from mass_probe.probes.base import FittedProbe, as_float32

__all__ = [
    "MLPProbeConfig",
    "TorchMLPRegressor",
    "fit_mlp_probe",
]

ArrayLike = Union[Sequence[float], np.ndarray]


@dataclass(frozen=True)
class MLPProbeConfig:
    """MLP probe hyper-parameters, verbatim from plan 8.3."""

    hidden_dim: int = 256
    activation: str = "gelu"
    dropout: float = 0.1
    optimizer: str = "adamw"
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-3
    batch_size: int = 256
    max_epochs: int = 200
    early_stopping_patience: int = 15
    selection_metric: str = "val_mae_log2"
    seed: int = 20260830
    device: str = "cpu"
    standardize: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.selection_metric != "val_mae_log2":
            raise ValueError("plan 8.3 fixes the selection metric to val_mae_log2")


class TorchMLPRegressor:
    """Thin ``predict``-only wrapper so the MLP fits the :class:`FittedProbe` API."""

    def __init__(self, module: Any, scaler: Any, device: str = "cpu") -> None:
        self.module = module
        self.scaler = scaler
        self.device = device

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict ``log2`` mass for ``X`` (float32, scaler applied)."""
        import torch

        features = as_float32(X)
        if self.scaler is not None:
            features = self.scaler.transform(features).astype(np.float32, copy=False)
        self.module.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(features)).to(self.device)
            out = self.module(tensor).reshape(-1)
        return out.cpu().numpy().astype(np.float64)


def _build_module(n_features: int, cfg: MLPProbeConfig) -> Any:
    """One hidden layer: ``Linear -> GELU -> Dropout -> Linear(1)``."""
    import torch
    from torch import nn

    activations = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}
    if cfg.activation not in activations:
        raise ValueError(f"unsupported activation {cfg.activation!r}")
    torch.manual_seed(cfg.seed)
    return nn.Sequential(
        nn.Linear(n_features, cfg.hidden_dim),
        activations[cfg.activation](),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden_dim, 1),
    )


def fit_mlp_probe(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    cfg: Optional[MLPProbeConfig] = None,
) -> FittedProbe:
    """Fit the plan-8.3 MLP, early-stopping on validation ``MAE_log2``.

    Reproducibility: weights are initialised under ``torch.manual_seed(cfg.seed)``
    and mini-batches are drawn from a local ``numpy.random.Generator(cfg.seed)``,
    so two runs with the same config and data agree exactly on CPU.  The global
    ``np.random`` state is never touched (plan 13.2).

    The parameters restored at the end are those of the best validation epoch,
    and that epoch is recorded as the probe's ``hyperparameter`` -- the honest
    accounting of the fact that early stopping *is* a hyper-parameter chosen on
    validation.

    Like the ridge probe, this function has no test parameter (plan 13.4);
    evaluate with :func:`mass_probe.probes.ridge.evaluate_probe`.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("fit_mlp_probe requires PyTorch; install the `probe` extra") from exc

    cfg = cfg or MLPProbeConfig()
    X_train_f = as_float32(X_train)
    X_val_f = as_float32(X_val)
    y_train_a = np.asarray(y_train, dtype=np.float64).reshape(-1)
    y_val_a = np.asarray(y_val, dtype=np.float64).reshape(-1)
    if X_train_f.shape[0] != y_train_a.size:
        raise ValueError(f"X_train has {X_train_f.shape[0]} rows but y_train has {y_train_a.size}")
    if X_val_f.shape[0] != y_val_a.size:
        raise ValueError(f"X_val has {X_val_f.shape[0]} rows but y_val has {y_val_a.size}")

    scaler = None
    if cfg.standardize:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(X_train_f)
        X_train_f = scaler.transform(X_train_f).astype(np.float32, copy=False)
        X_val_f = scaler.transform(X_val_f).astype(np.float32, copy=False)

    device = torch.device(cfg.device)
    module = _build_module(X_train_f.shape[1], cfg).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    train_x = torch.from_numpy(np.ascontiguousarray(X_train_f)).to(device)
    train_y = torch.from_numpy(np.ascontiguousarray(y_train_a.astype(np.float32))).to(device)
    val_x = torch.from_numpy(np.ascontiguousarray(X_val_f)).to(device)

    rng = np.random.default_rng(cfg.seed)
    n_train = train_x.shape[0]
    batch_size = min(cfg.batch_size, n_train)

    best_score = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, Any]] = None
    val_curve: List[Dict[str, Any]] = []
    epochs_without_improvement = 0

    for epoch in range(cfg.max_epochs):
        module.train()
        permutation = rng.permutation(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            batch = torch.from_numpy(permutation[start : start + batch_size].astype(np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = module(train_x[batch]).reshape(-1)
            loss = loss_fn(prediction, train_y[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) * int(batch.numel())

        module.eval()
        with torch.no_grad():
            val_pred = module(val_x).reshape(-1).cpu().numpy().astype(np.float64)
        val_mae = mae_log2(y_val_a, val_pred)
        val_curve.append(
            {
                "epoch": int(epoch),
                "train_loss": epoch_loss / max(n_train, 1),
                "val_mae_log2": val_mae,
                "val_r2": r2_score_raw(y_val_a, val_pred),
            }
        )

        if val_mae < best_score - 1e-12:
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

    estimator = TorchMLPRegressor(module, scaler, device=cfg.device)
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
        extra={"n_epochs_run": len(val_curve), "best_val_mae_log2": best_score},
    )
