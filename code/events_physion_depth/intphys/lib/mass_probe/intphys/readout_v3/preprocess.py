"""Train-fold-only, streaming channel standardization and optional PCA.

PCA is unwhitened and uses an exact fp64 covariance eigensolve. Memory is
O(D**2 + chunk_size * time * cells * D); no complete token matrix is kept.
"""
from __future__ import annotations

import numpy as np
import torch
import time


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("readout wall-clock budget exhausted")


def feature_shape(x):
    shape = tuple(x.shape)
    if len(shape) not in (3, 4) or min(shape) < 1:
        raise ValueError("features must be nonempty [N,T,D] or [N,T,cells,D]")
    return shape


def take_rows(x, indices):
    if isinstance(x, torch.Tensor):
        return x[torch.as_tensor(indices, device=x.device, dtype=torch.long)]
    return x[np.asarray(indices, dtype=np.int64)]


def to_tensor(x, device, dtype=torch.float64, *, validate=True):
    if isinstance(x, torch.Tensor):
        result = x.detach().to(device=device, dtype=dtype)
    else:
        result = torch.as_tensor(np.ascontiguousarray(x), device=device).to(dtype)
    if validate and not bool(torch.isfinite(result).all()):
        raise ValueError("features contain NaN or Inf")
    return result


class FoldPreprocessor:
    def __init__(self):
        self.mean = self.scale = self.components = self.pca_mean = None
        self.input_dim = self.output_dim = None
        self.pca_solver = "none"

    def fit(self, x, *, device="cuda", pca=False, pca_components=256,
            chunk_size=64, seed=0, spatial_mean=False, temporal_mean=False,
            deadline_monotonic=None):
        shape = feature_shape(x)
        if chunk_size < 1 or pca_components < 1:
            raise ValueError("chunk size and PCA dimension must be positive")
        self.device = torch.device(device)
        self.spatial_mean = bool(spatial_mean)
        self.temporal_mean = bool(temporal_mean)
        self.deadline_monotonic = deadline_monotonic
        self.input_dim = shape[-1]
        self.output_dim = self.input_dim
        self.components = self.pca_mean = None
        self.pca_solver = "none"
        finite = torch.ones((), device=self.device, dtype=torch.bool)
        count = 0
        mean = torch.zeros(self.input_dim, device=self.device, dtype=torch.float64)
        m2 = torch.zeros_like(mean)
        for start in range(0, shape[0], chunk_size):
            check_deadline(deadline_monotonic)
            z = self._tensor(x[start:start + chunk_size], validate=False).reshape(-1, self.input_dim)
            finite.logical_and_(torch.isfinite(z).all())
            n = z.shape[0]
            batch_mean = z.mean(0)
            delta = batch_mean - mean
            total = count + n
            m2 += (z - batch_mean).square().sum(0) + delta.square() * (count * n / total)
            mean += delta * (n / total)
            count = total
        if not bool(finite):
            raise ValueError("features contain NaN or Inf")
        var = m2 / count
        eps = torch.finfo(torch.float64).eps
        constant = var <= count * eps * var + (count * mean * eps).square()
        self.mean = mean
        self.scale = torch.where(constant, torch.ones_like(var), var.clamp_min(0).sqrt())
        if not pca:
            return self
        k = min(pca_components, self.input_dim, count - 1)
        if k < 1:
            raise ValueError("PCA needs at least two training instances")
        self.pca_mean = torch.zeros_like(mean)
        for start in range(0, shape[0], chunk_size):
            check_deadline(deadline_monotonic)
            z = self._standardize(x[start:start + chunk_size], validate=False).reshape(-1, self.input_dim)
            self.pca_mean += z.sum(0) / count

        del seed
        if self.temporal_mean and count * 2 < self.input_dim:
            blocks = []
            for start in range(0, shape[0], chunk_size):
                check_deadline(deadline_monotonic)
                blocks.append(self._standardize(x[start:start + chunk_size], validate=False).reshape(-1, self.input_dim) - self.pca_mean)
            matrix = torch.cat(blocks)
            gram = matrix @ matrix.T / (count - 1)
            eigenvalues, left = torch.linalg.eigh((gram + gram.T) / 2)
            selected = eigenvalues[-k:].flip(0)
            if bool((selected[-1] > eigenvalues[-1].clamp_min(0) * self.input_dim * torch.finfo(torch.float64).eps)):
                components = (matrix.T @ left[:, -k:].flip(1)).T / (selected * (count - 1)).sqrt()[:, None]
                pivot = components.abs().argmax(1)
                sign = components[torch.arange(k, device=self.device), pivot].sign()
                self.components = components * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
                self.output_dim = k
                self.pca_solver = "dual_gram_eigh"
                check_deadline(deadline_monotonic)
                return self
            del blocks, gram, eigenvalues, left, selected
            _, _, vectors = torch.linalg.svd(matrix, full_matrices=False)
            components = vectors[:k]
            pivot = components.abs().argmax(1)
            sign = components[torch.arange(k, device=self.device), pivot].sign()
            self.components = components * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
            self.output_dim = k
            self.pca_solver = "dual_degenerate_thin_svd"
            check_deadline(deadline_monotonic)
            return self
        cov = torch.zeros((self.input_dim, self.input_dim), device=self.device, dtype=torch.float64)
        for start in range(0, shape[0], chunk_size):
            check_deadline(deadline_monotonic)
            z = self._standardize(x[start:start + chunk_size], validate=False).reshape(-1, self.input_dim) - self.pca_mean
            cov.addmm_(z.T, z, beta=1, alpha=1 / (count - 1))
        check_deadline(deadline_monotonic)
        _, vectors = torch.linalg.eigh((cov + cov.T) / 2)
        check_deadline(deadline_monotonic)
        components = vectors[:, -k:].flip(1).T
        self.pca_solver = "streaming_covariance_eigh"
        pivot = components.abs().argmax(1)
        sign = components[torch.arange(k, device=self.device), pivot].sign()
        self.components = components * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
        self.output_dim = k
        return self

    def _tensor(self, x, *, validate=True):
        result = to_tensor(x, self.device, validate=validate)
        if self.spatial_mean and result.ndim == 4:
            result = result.mean(2)
        return result.mean(1, keepdim=True) if self.temporal_mean else result

    def _standardize(self, x, *, validate=True):
        if self.mean is None:
            raise RuntimeError("preprocessor has not been fitted")
        if feature_shape(x)[-1] != self.input_dim:
            raise ValueError("feature channel dimension changed")
        return (self._tensor(x, validate=validate) - self.mean) / self.scale

    def transform(self, x, *, device=None, dtype=torch.float32, _trusted=False):
        z = self._standardize(x, validate=not _trusted)
        if self.components is not None:
            z = (z - self.pca_mean) @ self.components.T
        return z.to(device=self.device if device is None else device, dtype=dtype)

    def state_dict(self):
        return {"mean": self.mean.detach().cpu(), "scale": self.scale.detach().cpu(),
                "components": None if self.components is None else self.components.detach().cpu(),
                "pca_mean": None if self.pca_mean is None else self.pca_mean.detach().cpu(),
                "input_dim": self.input_dim, "output_dim": self.output_dim,
                "pca_solver": self.pca_solver, "spatial_mean": self.spatial_mean,
                "temporal_mean": self.temporal_mean}
