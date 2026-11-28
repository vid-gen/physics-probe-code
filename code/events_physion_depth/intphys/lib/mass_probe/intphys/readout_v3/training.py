"""Inner-validation fitting and full outer-training fixed-epoch refitting.

No test set is accepted by the refit API. A bounded CUDA cache avoids repeated
host transfers when a fold fits; larger folds stream training/prediction chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch
from torch import nn

from mass_probe.material_pair.readout_gpu import fit_logistic_gpu
from .heads import HeadConfig, instances, make_head
from .preprocess import FoldPreprocessor, check_deadline, feature_shape, take_rows


@dataclass(frozen=True)
class TrainConfig:
    head: HeadConfig = field(default_factory=HeadConfig)
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    chunk_size: int = 64
    pca_components: int = 256
    deadline_monotonic: float | None = None
    cache_max_bytes: int = 2_500_000_000

    def __post_init__(self):
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("learning rate must be positive and weight decay nonnegative")
        if not 1 <= self.max_epochs <= 200:
            raise ValueError("max_epochs must be between 1 and 200")
        if min(self.batch_size, self.patience, self.chunk_size, self.pca_components) < 1:
            raise ValueError("batch size, patience, chunk size and PCA dimension must be positive")
        if self.cache_max_bytes < 0:
            raise ValueError("cache_max_bytes must be nonnegative")


def _labels(y, n):
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n or not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be a length-N binary 0/1 vector")
    if len(np.unique(y)) != 2:
        raise ValueError("training/validation require both binary classes")
    return y.astype(np.int64, copy=False)


def prepare_outer_refit_job(job):
    """Validate fixed-epoch refitting on the complete outer-training fold.

    Epochs are selected by the caller from training-only inner folds. No
    validation data or outer-test labels are accepted at this boundary.
    """
    if any(job.get(k) is not None for k in ("x_val", "y_val", "_outer_audit")):
        raise ValueError("outer refit accepts only outer-training data, never x_val/y_val")
    cfg = job["config"]
    if isinstance(cfg, HeadConfig):
        cfg = TrainConfig(head=cfg)
    result = dict(job, config=cfg)
    n = feature_shape(job["x_train"])[0]
    _labels(job["y_train"], n)
    if cfg.head.name.upper() == "R0":
        epochs = 1
        policy = "full outer-training logistic solve"
    else:
        epochs = job.get("epochs")
        if epochs is None or int(epochs) != epochs or not 1 <= epochs <= 200:
            raise ValueError("neural outer refit requires fixed epochs between 1 and 200")
        epochs = int(epochs)
        policy = "full outer-training fixed epochs from ceil(median inner best epochs)"
    result["epochs"] = epochs
    result["_outer_audit"] = {"policy": policy, "training_rows": n,
        "validation_rows": 0, "fixed_epochs": epochs, "outer_test_labels_used": False}
    return result


def _auc(y, score):
    """Exact rank AUC, including half credit for tied logits."""
    score = np.asarray(score, dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite prediction")
    order = np.argsort(score, kind="mergesort")
    s, ys = score[order], np.asarray(y)[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.repeat((starts + ends + 1) / 2, ends - starts)
    p = int(ys.sum())
    return float((ranks[ys == 1].sum() - p * (p + 1) / 2) / (p * (len(ys) - p)))


def _quad_groups(quad_ids, y):
    if quad_ids is None:
        raise ValueError("R2b requires quad_train IDs")
    ids = np.asarray(quad_ids)
    if ids.ndim != 1 or len(ids) != len(y):
        raise ValueError("quad_train must be a length-N vector")
    groups = {}
    for index, key in enumerate(ids.tolist()):
        if key is None or (isinstance(key, float) and math.isnan(key)):
            raise ValueError("quad IDs cannot be missing")
        groups.setdefault(key, []).append(index)
    result = []
    for key, rows in groups.items():
        if len(rows) != 4 or sorted(y[rows].tolist()) != [0, 0, 1, 1]:
            raise ValueError(f"R2b quad {key!r} must contain exactly four clips and 2+2 labels")
        result.append(np.asarray(rows, dtype=np.int64))
    return result


def quad_margin_loss(logits, labels, quad_ids, margin=1.0):
    """Mean hinge over all four impossible-vs-possible pairs per complete quad."""
    yt = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    groups = _quad_groups(quad_ids, yt)
    losses = []
    for rows in groups:
        pos = torch.as_tensor(rows[yt[rows] == 1], device=logits.device)
        neg = torch.as_tensor(rows[yt[rows] == 0], device=logits.device)
        losses.append(torch.relu(margin - (logits[pos, None] - logits[neg][None, :])).mean())
    return torch.stack(losses).mean()


class FittedProbe:
    def __init__(self, preprocessor, config, device, model=None, beta=None):
        self.preprocessor, self.config = preprocessor, config
        self.device = torch.device(device)
        self.model, self.beta = model, beta
        self.best_epoch = self.epochs = 0
        self.val_auc = float("nan")
        self.history = []
        self.solver_info = None
        self.cache_info = {"train_bytes": 0, "validation_bytes": 0}
        self._validation_x = self._validation_cache = None
        name = config.head.name.upper()
        self.input_semantics = ("temporal_mean_spatial_concat" if name == "R0" else
                                "spatiotemporal_cell_moment_bag" if name == "R1" else
                                "spatiotemporal_cells_with_recomputed_cell_local_temporal_delta" if name in {"R2", "R2B"} else
                                "spatiotemporal_cells_with_learned_time_positions")

    def to_device(self, device):
        """Move retained fit state after scoring to avoid accumulating CUDA fits."""
        from .fit_memory import move_probe_state
        return move_probe_state(self, device)

    @torch.no_grad()
    def predict(self, x, return_attention=False):
        if x.shape[0] == 0:
            result = np.empty(0, dtype=np.float64)
            return (result, None) if return_attention else result
        feature_shape(x)
        if self.model is not None:
            self.model.eval()
        logits, attention = [], []
        for start in range(0, x.shape[0], self.config.chunk_size):
            check_deadline(self.config.deadline_monotonic)
            if x is self._validation_x and self._validation_cache is not None:
                z = self._validation_cache[start:start + self.config.chunk_size]
            else:
                z = self.preprocessor.transform(x[start:start + self.config.chunk_size],
                                                dtype=torch.float64 if self.beta is not None else torch.float32)
            if self.beta is not None:
                score = instances(z).mean(1) @ self.beta[:-1] + self.beta[-1]
                weight = None
            else:
                score, weight = self.model(z, return_attention=True)
            logits.append(score.detach().cpu().numpy())
            if return_attention and weight is not None:
                attention.append(weight.detach().cpu().numpy())
        result = np.concatenate(logits)
        return (result, np.concatenate(attention) if attention else None) if return_attention else result

    def state_dict(self):
        return {"preprocessor": self.preprocessor.state_dict(), "config": self.config,
                "model": None if self.model is None else
                    {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "beta": None if self.beta is None else self.beta.detach().cpu(),
                "best_epoch": self.best_epoch, "epochs": self.epochs,
                "val_auc": self.val_auc, "history": self.history,
                "solver_info": self.solver_info, "input_semantics": self.input_semantics,
                "time_steps": None if self.model is None or not hasattr(self.model, "temporal_position")
                    else int(self.model.temporal_position.shape[0]),
                "cache_info": self.cache_info}


def _transformed_cache(x, prep, config, budget):
    """Bounded optional CUDA cache; fall back to streaming if allocation fails."""
    if prep.device.type != "cuda" or x is None or budget <= 0:
        return None, 0
    shape = list(feature_shape(x))
    if prep.spatial_mean and len(shape) == 4:
        shape.pop(2)
    if prep.temporal_mean:
        shape[1] = 1
    shape[-1] = prep.output_dim
    nbytes = math.prod(shape) * 4
    if nbytes > budget:
        return None, 0
    cache = None
    try:
        cache = torch.empty(shape, device=prep.device, dtype=torch.float32)
        for start in range(0, shape[0], config.chunk_size):
            check_deadline(config.deadline_monotonic)
            cache[start:start + config.chunk_size].copy_(prep.transform(x[start:start + config.chunk_size]))
    except torch.cuda.OutOfMemoryError:
        del cache
        torch.cuda.empty_cache()
        return None, 0
    return cache, nbytes


def _fit_logistic_active_columns(design, labels, *, C, row_chunk):
    """Drop exactly zero training columns, preserving the original solver/objective.

    Their optimum L2-penalized coefficients are exactly zero. Reinsert them so
    prediction and saved-state dimensions still match the full preprocessor.
    """
    active = torch.any(design != 0, dim=0)
    active_design = design[:, active].to(torch.float64)
    n, d = active_design.shape
    if d > 2 * n:
        u, singular, vt = torch.linalg.svd(active_design, full_matrices=False)
        compressed = u * singular
        small, info = fit_logistic_gpu(compressed, labels, C=C, row_chunk=row_chunk)
        reduced = torch.cat((vt.T @ small[:-1], small[-1:]))
        info = dict(info, newton_parameterization="complete-thin-svd-row-space",
                    newton_columns=n, rank_truncated=False)
    else:
        reduced, info = fit_logistic_gpu(active_design, labels, C=C, row_chunk=row_chunk)
        info = dict(info, newton_parameterization="active-columns", newton_columns=d)
    beta = torch.zeros(design.shape[1] + 1, device=design.device, dtype=reduced.dtype)
    beta[:-1][active] = reduced[:-1]
    beta[-1] = reduced[-1]
    info = dict(info, input_columns=int(design.shape[1]), active_columns=int(active.sum()))
    return beta, info


def _fit(x_train, y_train, config, seed, *, x_val=None, y_val=None,
         quad_train=None, pca=False, device="cuda", fixed_epochs=None):
    if isinstance(config, HeadConfig):
        config = TrainConfig(head=config)
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be TrainConfig or HeadConfig")
    shape = feature_shape(x_train)
    y_train = _labels(y_train, shape[0])
    if x_val is not None:
        feature_shape(x_val)
        if tuple(x_val.shape[1:]) != shape[1:]:
            raise ValueError("train and validation time/channel/cell dimensions differ")
        y_val = _labels(y_val, x_val.shape[0])
    if fixed_epochs is not None and (int(fixed_epochs) != fixed_epochs or not 1 <= fixed_epochs <= 200):
        raise ValueError("fixed refit epochs must be an integer between 1 and 200")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose device='cpu' for smoke tests")
    name = config.head.name.upper()
    groups = _quad_groups(quad_train, y_train) if name == "R2B" else None
    if groups is not None and config.batch_size < 4:
        raise ValueError("R2b batch_size must accommodate a complete four-clip quad")
    prep = FoldPreprocessor().fit(x_train, device=dev, pca=pca,
                                  pca_components=config.pca_components,
                                  chunk_size=config.chunk_size, seed=seed,
                                  spatial_mean=name == "R0",
                                  temporal_mean=name == "R0",
                                  deadline_monotonic=config.deadline_monotonic)
    if name == "R0":
        blocks = []
        for start in range(0, shape[0], config.chunk_size):
            check_deadline(config.deadline_monotonic)
            blocks.append(instances(prep.transform(x_train[start:start + config.chunk_size],
                                                   dtype=torch.float64)).mean(1))
        design = torch.cat(blocks)
        beta, info = _fit_logistic_active_columns(design, y_train, C=config.head.l2_C,
                                                  row_chunk=config.chunk_size)
        check_deadline(config.deadline_monotonic)
        probe = FittedProbe(prep, config, dev, beta=beta)
        probe.best_epoch = probe.epochs = 1
        probe.solver_info = info
        if x_val is not None:
            probe.val_auc = _auc(y_val, probe.predict(x_val))
        return probe
    fork_devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(int(seed))
        model_dim = prep.output_dim
        model = make_head(model_dim, config.head, time_steps=shape[1]).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        probe = FittedProbe(prep, config, dev, model=model)
        train_cache, train_bytes = _transformed_cache(x_train, prep, config, config.cache_max_bytes)
        val_cache, val_bytes = _transformed_cache(x_val, prep, config, config.cache_max_bytes - train_bytes)
        probe.cache_info = {"train_bytes": train_bytes, "validation_bytes": val_bytes}
        if val_cache is not None:
            probe._validation_x, probe._validation_cache = x_val, val_cache
        rng = np.random.default_rng(seed)
        criterion = nn.BCEWithLogitsLoss()
        best_state, best_auc, stale = None, -float("inf"), 0
        epochs = int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
        for epoch in range(1, epochs + 1):
            check_deadline(config.deadline_monotonic)
            model.train()
            if groups is None:
                order = rng.permutation(shape[0])
                batches = [order[start:start + config.batch_size] for start in range(0, shape[0], config.batch_size)]
            else:
                order = rng.permutation(len(groups))
                per_batch = config.batch_size // 4
                batches = [np.concatenate([groups[i] for i in order[start:start + per_batch]])
                           for start in range(0, len(groups), per_batch)]
            loss_sum, count = 0.0, 0
            for indices in batches:
                check_deadline(config.deadline_monotonic)
                z = (take_rows(train_cache, indices) if train_cache is not None else
                     prep.transform(take_rows(x_train, indices)))
                y = torch.as_tensor(y_train[indices], device=dev, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                logits = model(z)
                loss = criterion(logits, y)
                if groups is not None:
                    qlogits, qlabels = logits.reshape(-1, 4), y.reshape(-1, 4)
                    positives = qlogits[qlabels == 1].reshape(-1, 2)
                    negatives = qlogits[qlabels == 0].reshape(-1, 2)
                    rank = torch.relu(config.head.ranking_margin -
                                      (positives[:, :, None] - negatives[:, None, :])).mean()
                    loss = loss + config.head.ranking_lambda * rank
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("training produced nonfinite loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                count += len(indices)
            probe.epochs = epoch
            row = {"epoch": epoch, "train_loss": loss_sum / count}
            if x_val is not None:
                auc = _auc(y_val, probe.predict(x_val))
                row["val_auc"] = auc
                if auc > best_auc + 1e-12:
                    best_auc, stale = auc, 0
                    probe.best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
            probe.history.append(row)
            if x_val is not None and stale >= config.patience:
                break
        if x_val is not None:
            model.load_state_dict(best_state)
            probe.val_auc = best_auc
        else:
            probe.best_epoch = epochs
        model.eval()
        probe._validation_x = probe._validation_cache = None
    return probe


def fit_probe(x_train, y_train, x_val, y_val, config, seed,
              quad_train=None, pca=False, device="cuda"):
    """Fit on the inner training fold; select epochs only using inner-val AUC."""
    if x_val is None or y_val is None:
        raise ValueError("fit_probe requires an inner validation set; use refit_probe for outer refits")
    return _fit(x_train, y_train, config, seed, x_val=x_val, y_val=y_val,
                quad_train=quad_train, pca=pca, device=device)


def refit_probe(x_train, y_train, config, seed, epochs=None,
                quad_train=None, pca=False, device="cuda", group_train=None):
    """Refit the complete outer-training fold for inner-selected fixed epochs."""
    job = prepare_outer_refit_job(dict(x_train=x_train, y_train=y_train, config=config,
        seed=seed, epochs=epochs, quad_train=quad_train, pca=pca, group_train=group_train))
    probe = _fit(job["x_train"], job["y_train"], job["config"], seed,
        x_val=job.get("x_val"), y_val=job.get("y_val"), quad_train=job.get("quad_train"),
        pca=pca, device=device, fixed_epochs=job["epochs"])
    probe.outer_audit = job["_outer_audit"]
    return probe
