"""NumPy-only multi-target LEACE, frozen linear readouts and training-set preprocessing.

All ``fit`` inputs must be restricted by the caller to the training/development split; this module reads no data,
selects no hyperparameters and never refits statistics on validation or test data.  The erasure guarantee concerns the
linear covariance of the fitted samples; it does not imply population independence or zero test-set covariance.
"""

import re

import numpy as np


ALPHAS = (.001, .01, .1, 1., 10., 100., 1000.)


def _matrix(x, name="x", width=None):
    """Check a finite real 2-D array; the input data are left unchanged."""
    result = np.asarray(x, dtype=float)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if width is not None and result.shape[1] != width:
        raise ValueError(f"{name} must have feature dimension {width}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _targets(y, n):
    """Accept scalar targets (n,) or multi-output targets (n,k) without changing the output convention."""
    result = np.asarray(y, dtype=float)
    if result.ndim not in (1, 2) or result.shape[0] != n:
        raise ValueError("y must be (n,) or (n,k) with the same number of samples as x")
    if result.ndim == 2 and result.shape[1] == 0:
        raise ValueError("y must contain at least one target")
    if not np.isfinite(result).all():
        raise ValueError("y must be finite")
    return result


def _frozen(value):
    """Copy and freeze fitted parameters so that later changes of external arrays cannot affect the fit."""
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _nonnegative(value, name):
    """Check a finite non-negative scalar."""
    if np.ndim(value) != 0 or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return float(value)


class Representation:
    """Estimate standardisation and optional PCA on the fit input only; transform never updates parameters.

    For compatibility with earlier experiments ``raw`` still means per-feature standardisation; ``full`` and
    ``standardized`` are equivalent to it.  ``pca16`` or ``pcaK`` keep min(K,n_train-1,d) components after
    standardisation; ``space='pca', n_components=K`` is also accepted.
    """

    def fit(self, x, space="raw", n_components=None):
        """Fit mean, scale and PCA on the training samples given by the caller."""
        x = _matrix(x)
        self.mean = _frozen(x.mean(axis=0))
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.
        self.scale = _frozen(scale)
        self.components = None
        matched = re.fullmatch(r"pca([1-9][0-9]*)", space)
        if matched or space == "pca":
            k = int(matched.group(1)) if matched else n_components
            if (not isinstance(k, (int, np.integer)) or isinstance(k, bool)
                    or k < 1 or len(x) < 2):
                raise ValueError("PCA needs a positive integer number of components and at least two training samples")
            if matched and n_components is not None and n_components != k:
                raise ValueError("space and n_components specify different numbers of components")
            _, _, vt = np.linalg.svd((x - self.mean) / self.scale,
                                    full_matrices=False)
            self.components = _frozen(vt[:min(k, len(x) - 1, x.shape[1])])
        elif space not in ("raw", "full", "standardized"):
            raise ValueError("unknown representation space; use raw, full, standardized or pcaK")
        elif n_components is not None:
            raise ValueError("n_components only applies to PCA")
        self.space = space
        return self

    def transform(self, x):
        """Apply the frozen statistics; never reads labels or refits."""
        x = _matrix(x, width=len(self.mean))
        z = (x - self.mean) / self.scale
        return z if self.components is None else z @ self.components.T


class LinearHead:
    """Ridge with an unpenalised intercept, for scalar and multi-output readouts."""

    def fit(self, x, y, alpha=1.):
        """Solve the ridge only from the fit input; alpha=0 uses the stable minimum-norm solution."""
        x = _matrix(x)
        y = _targets(y, len(x))
        self.alpha = _nonnegative(alpha, "alpha")
        self.mean = _frozen(x.mean(axis=0))
        target_mean = y.mean(axis=0)
        self.intercept = (float(target_mean) if y.ndim == 1
                          else _frozen(target_mean))
        u, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        if self.alpha == 0:
            cutoff = np.finfo(float).eps * max(x.shape) * s[0]
            factors = np.divide(1., s, out=np.zeros_like(s), where=s > cutoff)
        else:
            factors = s / (s * s + self.alpha)
        projected = u.T @ (y - target_mean)
        weighted = factors * projected if y.ndim == 1 else factors[:, None] * projected
        self.weight = _frozen(vt.T @ weighted)
        return self

    def predict(self, x):
        """Predict with frozen weights; scalar targets return (n,), multi-output targets (n,k)."""
        x = _matrix(x, width=len(self.mean))
        return (x - self.mean) @ self.weight + self.intercept


class RankREdit:
    """Low-rank affine concept edit; a and b are both (d,r), no d x d matrix is formed.

    ``component(x) = (x-mean) @ a @ b.T``.  The LEACE construction satisfies b.T@a=I, so full-dose deletion is
    idempotent; fractional doses are not in general.  rank=0 is the identity edit.
    """

    def __init__(self, mean, a, b):
        """Copy and freeze the given two factors; the constructor is responsible for the projection property."""
        mean = np.asarray(mean, dtype=float)
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if (mean.ndim != 1 or len(mean) == 0 or a.ndim != 2
                or a.shape != b.shape or a.shape[0] != len(mean)
                or not all(np.isfinite(t).all() for t in (mean, a, b))):
            raise ValueError("mean must be (d,), a and b finite (d,r) arrays of the same shape")
        self.mean, self.a, self.b = map(_frozen, (mean, a, b))
        self.rank = a.shape[1]

    def component(self, x):
        """Extract the concept component relative to the fitted mean; output has the shape of x."""
        x = _matrix(x, width=len(self.mean))
        return ((x - self.mean) @ self.a) @ self.b.T

    @staticmethod
    def _dose(dose):
        """Doses may be finite positive / negative numbers or extrapolations; implicit per-sample broadcasting is forbidden."""
        if np.ndim(dose) != 0 or not np.isfinite(dose):
            raise ValueError("dose must be a finite scalar")
        return float(dose)

    def erase(self, x, dose=1.):
        """Delete the concept component with strength dose; dose=0 returns an unchanged new array."""
        x = _matrix(x, width=len(self.mean))
        return x - self._dose(dose) * self.component(x)

    def swap(self, x, donor, dose=1.):
        """Replace, row by row, the concept component by the donor's, keeping the receiver's remaining components."""
        x = _matrix(x, width=len(self.mean))
        donor = _matrix(donor, name="donor", width=len(self.mean))
        if donor.shape != x.shape:
            raise ValueError("donor and x must have the same shape")
        return x + self._dose(dose) * (self.component(donor) - self.component(x))


class LeaceBasis:
    """Cache the SVD of the centred features so that several targets or shuffled labels can be fitted on the same development set.

    Centred X=U diag(s) V.T.  Take the effective column space Q of the left singular vectors of U.T@(centred Y) and set
    a=V@(sqrt(n)/s[:,None]*Q), b=V@(s[:,None]/sqrt(n)*Q).  This generalises the earlier rank-1 formula, keeps the true
    numerical rank of the input features and never inverts zero singular values.
    """

    def __init__(self, x, rcond=1e-10):
        """Cache the mean and the effective feature subspace of the given fit samples only."""
        x = _matrix(x)
        self.rcond = _nonnegative(rcond, "rcond")
        mean = x.mean(axis=0)
        constant = np.all(x == x[0], axis=0)
        mean[constant] = x[0, constant]
        self.mean, self.n = _frozen(mean), len(x)
        u, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        cutoff = max(self.rcond, np.finfo(float).eps * max(x.shape)) * s[0]
        keep = s > cutoff
        self.u, self.s, self.v = map(_frozen, (u[:, keep], s[keep], vt[keep].T))
        self.rank = len(self.s)

    def _edit(self, q):
        """Convert an orthonormal concept basis in whitened coordinates into the two feature-space factors."""
        a = self.v @ ((np.sqrt(self.n) / self.s)[:, None] * q)
        b = self.v @ ((self.s / np.sqrt(self.n))[:, None] * q)
        return RankREdit(self.mean, a, b)

    def fit(self, y, rcond=1e-10, atol=1e-14):
        """Fit the effective covariance column space of a scalar or multi-output target.

        atol is the absolute zero threshold of the whitened cross-covariance, as in the earlier scalar implementation;
        rcond drops relatively tiny singular values, and a floating-point error bound additionally prevents zero
        covariance from being taken as signal.  Constant labels, zero feature covariance and repeated targets reduce the
        rank safely and may return rank=0.
        """
        y = _targets(y, self.n)
        rcond, atol = _nonnegative(rcond, "rcond"), _nonnegative(atol, "atol")
        if y.ndim == 1:
            y = y[:, None]
        centered = y - y.mean(axis=0)
        centered[:, np.all(y == y[0], axis=0)] = 0.
        if self.rank == 0:
            return self._edit(np.empty((0, 0)))
        cross = self.u.T @ centered
        q, singular, _ = np.linalg.svd(cross, full_matrices=False)
        roundoff = (np.finfo(float).eps * max(self.n, self.rank, y.shape[1])
                    * np.linalg.norm(centered))
        cutoff = max(rcond * singular[0], atol * np.sqrt(self.n), roundoff)
        return self._edit(q[:, singular > cutoff])

    def random_edit(self, rank, rng):
        """Randomly sample a rank-dimensional concept projection in the same whitened support; perturbation norms are not matched yet."""
        if (not isinstance(rank, (int, np.integer)) or isinstance(rank, bool)
                or rank < 0 or rank > self.rank):
            raise ValueError("random concept rank must lie between 0 and the effective feature rank")
        q, _ = np.linalg.qr(rng.normal(size=(self.rank, rank)), mode="reduced")
        return self._edit(q)


def random_delta(x, reference, rng, basis=None, donor=None, rank=1):
    """Random rank-r subspace perturbations with per-sample matched norms.

    The random subspace is sampled from rng; the direction is the projection of x (or donor - x) onto it, scaled only
    by the row-wise Euclidean norm of reference, so the perturbations span at most rank dimensions.  basis can restrict
    the subspace to the training feature support (e.g. LeaceBasis.v); if omitted the full space is used.  Callers who
    want the fitted mean as origin pass x - mean.  This norm matching is not a linear projection and is not claimed to
    be idempotent.  donor must be a pairwise-swap index; reference swaps of equal strength give exactly antisymmetric
    perturbations.  When a projection is exactly zero, the first vector of the random subspace is the deterministic
    fallback.
    """
    x = _matrix(x)
    reference = _matrix(reference, name="reference", width=x.shape[1])
    if reference.shape != x.shape:
        raise ValueError("reference and x must have the same shape")
    if (not isinstance(rank, (int, np.integer)) or isinstance(rank, bool) or rank < 0):
        raise ValueError("rank must be a non-negative integer")
    target_norm = np.linalg.norm(reference, axis=1)
    pairs = None
    if donor is not None:
        pairs = np.asarray(donor)
        if (pairs.shape != (len(x),) or not np.issubdtype(pairs.dtype, np.integer)
                or np.any(pairs < 0) or np.any(pairs >= len(x))
                or not np.array_equal(pairs[pairs], np.arange(len(x)))):
            raise ValueError("donor must be pairwise-swap integer indices")
        if not np.allclose(target_norm, target_norm[pairs], rtol=1e-10, atol=1e-12):
            raise ValueError("paired opposite reference perturbations must have equal norms")
        if np.any((pairs == np.arange(len(x))) & (target_norm > 0)):
            raise ValueError("a self-swap may only have a zero reference perturbation")
    if rank == 0:
        if np.any(target_norm > 0):
            raise ValueError("a zero-rank space cannot match non-zero perturbations")
        return np.zeros_like(x)
    support = None
    support_rank = x.shape[1]
    if basis is not None:
        basis = np.asarray(basis, dtype=float)
        if (basis.ndim != 2 or basis.shape[0] != x.shape[1]
                or not np.isfinite(basis).all()):
            raise ValueError("basis must be a finite (d,k) array")
        u, s, _ = np.linalg.svd(basis, full_matrices=False)
        keep = s > (np.finfo(float).eps * max(basis.shape) * s[0] if len(s) else 0)
        support = u[:, keep]
        support_rank = support.shape[1]
    if rank > support_rank:
        raise ValueError("rank exceeds the available dimension of the random space")
    q, _ = np.linalg.qr(rng.normal(size=(support_rank, rank)), mode="reduced")
    directions = q if support is None else support @ q
    source = x if pairs is None else x[pairs] - x
    projected = (source @ directions) @ directions.T
    norm = np.linalg.norm(projected, axis=1)
    zero = norm == 0
    if np.any(zero):
        signs = (np.ones(len(x)) if pairs is None
                 else np.where(np.arange(len(x)) < pairs, 1., -1.))
        projected[zero] = signs[zero, None] * directions[:, 0]
        norm[zero] = np.linalg.norm(projected[zero], axis=1)
    delta = projected * (target_norm / norm)[:, None]
    assert np.allclose(np.linalg.norm(delta, axis=1), target_norm, rtol=1e-10, atol=1e-12)
    if pairs is not None:
        assert np.allclose(delta[pairs], -delta, rtol=1e-10, atol=1e-12)
    return delta
