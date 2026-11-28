"""Fixed-head evaluation for the camera-transfer readouts: video-weighted / base-condition-weighted metrics and a shared
resampling that keeps whole groups with their multiplicities.

No model is fitted; the draw_plan of one task/seed is saved once and reused by all models / views / branches.  The three
seeds are not pooled, and two independent model intervals are never used in place of a paired interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss
import f_math as M


def group_weights(groups):
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def metric_point(y, prediction, target, weights=None):
    y, p = M.validate_y(y, target), M.finite_array(prediction)
    if y.shape != p.shape:
        raise ValueError("metrics forbid shape broadcasting")
    w = np.ones(len(y), dtype=float) if weights is None else M.finite_array(weights, 1)
    if w.shape != (len(y),) or (w <= 0).any():
        raise ValueError("invalid metric weights")
    w = w / w.sum()
    if target == "future_contact":
        if ((p < 0) | (p > 1)).any():
            raise ValueError("contact predictions must be probabilities")
        both = len(np.unique(y)) == 2
        recall = [float(np.sum(w[y == c] * ((p[y == c] >= .5) == c)) / w[y == c].sum()) for c in (0, 1) if (y == c).any()]
        return {"auroc": float(roc_auc_score(y, p, sample_weight=w)) if both else None,
                "logloss": float(log_loss(y, p, sample_weight=w, labels=[0, 1])),
                "brier": float(w @ ((p - y) ** 2)),
                "balanced_accuracy": float(np.mean(recall)) if both else None}
    expand = w[:, None] if y.ndim == 2 else w
    center = (expand * y).sum(0)
    denom = float(np.sum(expand * (y - center) ** 2))
    r2 = float(1 - np.sum(expand * (y - p) ** 2) / denom) if denom > 1e-18 else None
    if target == "direction":
        valid = np.linalg.norm(p, axis=1) >= 1e-8
        error = np.full(len(y), 180., dtype=float)
        a = np.arctan2(y[valid, 1], y[valid, 0])
        b = np.arctan2(p[valid, 1], p[valid, 0])
        error[valid] = np.rad2deg(np.abs(np.angle(np.exp(1j * (b - a)))))
        return {"angular_mae_deg_all": float(w @ error),
                "angular_mae_deg_valid": float(w[valid] @ error[valid] / w[valid].sum()) if valid.any() else None,
                "valid_coverage": float(w[valid].sum()), "near_zero_fraction": float(w[~valid].sum()), "vector_r2": r2}
    mse = float(w @ ((y - p) ** 2))
    return {"r2": r2, "rmse": float(np.sqrt(mse)), "mae": float(w @ np.abs(y - p))}


def metrics_both_weights(y, p, target, groups):
    if len(groups) != len(y):
        raise ValueError("group identities are not aligned")
    return {"video_equal": metric_point(y, p, target),
            "condition_equal": metric_point(y, p, target, group_weights(groups))}


@dataclass(frozen=True)
class DrawPlan:
    groups: tuple
    indices: np.ndarray
    seed: int = 92341

    @classmethod
    def create(cls, groups):
        units = tuple(sorted(set(str(g) for g in groups)))
        if len(units) < 2:
            raise ValueError("group bootstrap needs at least two independent groups")
        draws = np.random.default_rng(92341).integers(len(units), size=(1000, len(units)))
        draws.flags.writeable = False
        return cls(units, draws)

    @property
    def fingerprint(self):
        body = "\n".join(self.groups).encode() + self.indices.astype("<i8").tobytes()
        return sha256(body).hexdigest()

    def rows(self, groups, draw):
        groups = np.asarray(groups)
        if tuple(sorted(set(str(g) for g in groups))) != self.groups:
            raise ValueError("bootstrap group set changed; no convenient resample may be drawn for a model/view")
        if self.indices.shape != (1000, len(self.groups)) or self.seed != 92341:
            raise ValueError("draw plan does not match the fixed count/seed")
        members = [np.flatnonzero(groups == g) for g in self.groups]
        return np.concatenate([members[int(j)] for j in self.indices[draw]])


def interval(values):
    valid = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return {"ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
            "valid_bootstrap": int(len(valid)), "requested_bootstrap": 1000}


def paired_bootstrap(y, predictions, target, groups, plan, pairs):
    """For pairs (a,b) always report b-a; all input predictions must already be aligned on the same test identities.

    Several models, views and branches can be given at once; all reuse the same draws matrix.
    The condition-weighted 1/n_group per row comes from the original group and is not re-deduplicated after resampling.
    """
    y = M.validate_y(y, target)
    predictions = {k: M.finite_array(v) for k, v in predictions.items()}
    if not predictions or any(v.shape != y.shape for v in predictions.values()):
        raise ValueError("paired prediction shapes differ")
    if any(a not in predictions or b not in predictions for a, b in pairs):
        raise ValueError("model of the paired comparison does not exist")
    groups = np.asarray(groups)
    if len(groups) != len(y):
        raise ValueError("test groups are not aligned")
    plan.rows(groups, 0)
    output = {"draw_plan_sha256": plan.fingerprint, "groups": list(plan.groups),
              "seed": plan.seed, "repetitions": 1000,
              "scope": "conditional_on_fixed_heads_no_refit_no_multiple_testing_correction",
              "point": {k: metrics_both_weights(y, v, target, groups) for k, v in predictions.items()}, "intervals": {}, "paired_b_minus_a": {}}
    base_w = group_weights(groups)
    for weighting in ("video_equal", "condition_equal"):
        points = {k: output["point"][k][weighting] for k in predictions}
        cache = {k: {m: [] for m in points[k]} for k in predictions}
        pair_cache = {(a, b): {m: [] for m in points[a]} for a, b in pairs}
        for j in range(1000):
            ix = plan.rows(groups, j)
            w = None if weighting == "video_equal" else base_w[ix]
            values = {k: metric_point(y[ix], p[ix], target, w) for k, p in predictions.items()}
            for k in predictions:
                for m, v in values[k].items():
                    cache[k][m].append(v)
            for a, b in pairs:
                for m in pair_cache[a, b]:
                    av, bv = values[a][m], values[b][m]
                    pair_cache[a, b][m].append(None if av is None or bv is None else bv - av)
        output["intervals"][weighting] = {k: {m: interval(v) for m, v in cols.items()} for k, cols in cache.items()}
        output["paired_b_minus_a"][weighting] = {}
        for (a, b), cols in pair_cache.items():
            entry = {}
            for m, values in cols.items():
                av, bv = points[a][m], points[b][m]
                entry[m] = dict(interval(values), point=None if av is None or bv is None else bv - av)
            output["paired_b_minus_a"][weighting][f"{b} - {a}"] = entry
    return output
