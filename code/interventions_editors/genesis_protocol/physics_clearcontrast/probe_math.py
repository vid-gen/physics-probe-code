"""Readout math only, independently unit-testable; never reads the test set or touches files."""
from __future__ import annotations
import numpy as np

ALPHAS = [.001, .01, .1, 1., 10., 100., 1000.]


class Representation:
    """Training samples determine per-dimension mean, standard deviation and PCA directions; validation/test only transform."""
    def fit(self, x, space):
        x = np.asarray(x, dtype=np.float64)
        if len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('preprocessing needs at least two finite training samples')
        if space not in ('pca16', 'raw'):
            raise ValueError(space)
        self.mean = x.mean(0)
        self.scale = x.std(0)
        self.scale[self.scale < 1e-12] = 1.
        z = (x - self.mean) / self.scale
        self.components = None
        if space == 'pca16':
            _, _, vt = np.linalg.svd(z, full_matrices=False)
            self.components = vt[:min(16, len(x) - 1, x.shape[1])]
        return self

    def transform(self, x):
        z = (x - self.mean) / self.scale
        return z if self.components is None else z @ self.components.T


def decomposition(x):
    mean = x.mean(0)
    u, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, u, s, vt


def fit_decomposed(factor, y, alpha):
    """Closed-form ridge: minimise squared error + alpha x sum of squared weights; the intercept is not penalised."""
    mean, u, s, vt = factor
    y = np.asarray(y)
    ym = y.mean(0)
    uy = u.T @ (y - ym)
    shrink = s / (s * s + alpha)
    weight = vt.T @ (shrink[:, None] * uy if y.ndim == 2 else shrink * uy)
    return mean, ym, weight


def regress_fit(x, y, alpha):
    return fit_decomposed(decomposition(x), y, alpha)


def regress_predict(model, x):
    mean, intercept, weight = model
    return (x - mean) @ weight + intercept


def r2(y, p):
    """R^2 is undefined when the target has no variance; return None instead of faking 0 or 1."""
    denominator = float(np.sum((y - np.mean(y, axis=0)) ** 2))
    return float(1 - np.sum((y - p) ** 2) / denominator) if denominator > 1e-18 else None


def angular_errors(y, p):
    truth = np.arctan2(y[:, 1], y[:, 0])
    prediction = np.arctan2(p[:, 1], p[:, 0])
    return np.rad2deg(np.abs(np.angle(np.exp(1j * (prediction - truth)))))
