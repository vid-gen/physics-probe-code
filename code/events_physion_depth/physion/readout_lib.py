"""Physion++ readout numerics (GPU torch fp64).

* standardize(): sklearn StandardScaler semantics on the fit rows (population std, ~0 scale -> 1).
* Logistic: objective C*sum(BCE) + ||w||^2/2, intercept unpenalised (sklearn C definition, same as
  ssv2_collision_probe/code/readout/numerics.py LogisticModel). Solved exactly in the row space of the
  standardised design: Z = U S V^T, w = V c (the L2 optimum lies in span(V)), so Newton runs on the n x r
  matrix U S instead of n x d. Equality with LogisticModel is checked in tests/test_readout.py (<=1e-6).
* Ridge: (Z'Z + a I)^-1 Z'(y - ybar), all alphas from one thin SVD (as mass_probe ridge_torch); checked
  against sklearn Ridge(solver='svd') in tests/test_readout.py.
* MLP 256-64 (Physion++ appendix readout): Linear(D,256)-ReLU-Linear(256,64)-ReLU-Linear(64,1), BCE, AdamW.
"""
from __future__ import annotations

import math

import numpy as np
import torch

DT = torch.float64


def standardize(xfit: torch.Tensor):
    mean = xfit.mean(0)
    scale = xfit.var(0, unbiased=False).sqrt()
    scale = torch.where(scale < 10 * np.finfo(np.float64).eps, torch.ones_like(scale), scale)
    return mean, scale


def _newton_logistic(F: torch.Tensor, y: torch.Tensor, C: float, beta0=None, max_iter=100, tol=1e-12):
    """min C*sum(softplus(eta)-y*eta) + ||c||^2/2, eta = F c + b (b unpenalised). F (n,r) fp64."""
    n, r = F.shape
    xa = torch.cat([F, torch.ones((n, 1), dtype=DT, device=F.device)], 1)
    reg = torch.ones(r + 1, dtype=DT, device=F.device)
    reg[-1] = 0
    beta = torch.zeros(r + 1, dtype=DT, device=F.device) if beta0 is None else beta0.clone()

    def obj(b):
        eta = xa @ b
        return float(C * (torch.nn.functional.softplus(eta) - y * eta).sum() + 0.5 * (reg * b.square()).sum()), eta

    f, eta = obj(beta)
    info = dict(n_iter=0, converged=False)
    for it in range(max_iter + 1):
        p = torch.sigmoid(eta)
        g = C * (xa.T @ (p - y)) + reg * beta
        ginf = float(g.abs().max()) / (C * n)
        if ginf <= tol:
            info['converged'] = True
            break
        if it == max_iter:
            break
        wts = C * p * torch.sigmoid(-eta)
        h = torch.diag(reg) + xa.T @ (xa * wts[:, None])
        L, bad = torch.linalg.cholesky_ex(h)
        if int(bad):
            L = torch.linalg.cholesky(h + max(1e-12, 1e-12 * float(h.diagonal().mean())) * torch.eye(r + 1, dtype=DT, device=F.device))
        step = -torch.cholesky_solve(g[:, None], L)[:, 0]
        gd = float(g @ step)
        t = 1.0
        while True:
            fn, etan = obj(beta + t * step)
            if fn <= f + 1e-4 * t * gd or (t == 1 and -gd <= 1e-12 * max(1.0, abs(f))):
                break
            t *= 0.5
            if t < 1e-12:
                break
        if t < 1e-12:
            break
        beta = beta + t * step
        f, eta = fn, etan
        info['n_iter'] = it + 1
    info['grad_inf'] = ginf
    return beta, info


class Design:
    """Standardised fit design and its thin SVD, shared by logistic and ridge fits on the same rows."""

    def __init__(self, Xfit: torch.Tensor):
        self.mean, self.scale = standardize(Xfit)
        Z = (Xfit - self.mean) / self.scale
        self.U, self.S, self.Vh = torch.linalg.svd(Z, full_matrices=False)

    def z(self, X):
        return (X - self.mean) / self.scale


class RowSpaceLogistic:
    """Standardise on fit rows, SVD, Newton in the row space; fits a list of C values (warm-started)."""

    def __init__(self, Xfit: torch.Tensor, yfit: torch.Tensor, design: Design | None = None):
        dsg = design or Design(Xfit)
        self.mean, self.scale = dsg.mean, dsg.scale
        U, S, Vh = dsg.U, dsg.S, dsg.Vh
        keep = S > S[0] * 1e-10
        self.F = U[:, keep] * S[keep]
        self.V = Vh[keep].T
        self.y = yfit.to(DT)

    def fit(self, C: float, beta0=None):
        beta, info = _newton_logistic(self.F, self.y, float(C), beta0)
        w = self.V @ beta[:-1]
        return w, beta[-1], beta, info

    def decision(self, X: torch.Tensor, w, b):
        return ((X - self.mean) / self.scale) @ w + b


def logistic_state(mean, scale, w, b, C, info):
    return dict(kind='logistic_l2', C=float(C), scaler_mean=mean.cpu().numpy(), scaler_scale=scale.cpu().numpy(),
                coef=w.cpu().numpy(), intercept=float(b), solver=dict(info))


class Ridge:
    def __init__(self, Xfit: torch.Tensor, yfit: torch.Tensor, design: Design | None = None):
        dsg = design or Design(Xfit)
        self.mean, self.scale = dsg.mean, dsg.scale
        self.ymean = yfit.mean()
        self.U, self.S, self.Vh = dsg.U, dsg.S, dsg.Vh
        self.Uty = self.U.T @ (yfit - self.ymean)

    def coefs(self, alphas):
        a = torch.as_tensor(np.asarray(alphas, dtype=np.float64), device=self.S.device)
        filt = self.S[:, None] / (self.S[:, None] ** 2 + a[None, :])
        return self.Vh.T @ (filt * self.Uty[:, None])

    def predict(self, X, W):
        return ((X - self.mean) / self.scale) @ W + self.ymean


def ridge_state(r: Ridge, w, alpha):
    return dict(kind='ridge', alpha=float(alpha), scaler_mean=r.mean.cpu().numpy(), scaler_scale=r.scale.cpu().numpy(),
                coef=w.cpu().numpy(), intercept=float(r.ymean))


class MLP(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)[:, 0]


def train_mlp(Xfit, yfit, Xevals, seed, epochs, lr=1e-3, wd=1e-2, batch=64):
    """Standardise on fit rows; returns per-epoch probabilities for each eval matrix: list of (epochs, n_eval)
    and the final state_dict. Float32 training on GPU."""
    mean, scale = standardize(Xfit)
    f = lambda X: ((X - mean) / scale).float()
    Zf, ys = f(Xfit), yfit.float()
    Ze = [f(X) for X in Xevals]
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    torch.manual_seed(int(seed))
    m = MLP(Zf.shape[1]).to(Zf.device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    hist = [[] for _ in Ze]
    n = len(Zf)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g).to(Zf.device)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad(set_to_none=True)
            lossf(m(Zf[idx]), ys[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            for k, Z in enumerate(Ze):
                hist[k].append(torch.sigmoid(m(Z)).double())
    st = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    st['_scaler_mean'] = mean.cpu(); st['_scaler_scale'] = scale.cpu()
    return [torch.stack(h) for h in hist], st


def auroc(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float('nan')
    _, bins = np.unique(s, return_inverse=True)
    pos = np.bincount(bins, weights=y); neg = np.bincount(bins, weights=1 - y, minlength=len(pos))
    return float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (npos * nneg))


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float('nan')


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def bootstrap_ci(fn, arrays, n_boot=1000, seed=20261024):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v = fn(*[a[i] for a in arrays])
        if math.isfinite(v):
            vals.append(v)
    if not vals:
        return [float('nan'), float('nan')]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


class FoldDesigns:
    """Standardised designs for every (group, fold): fit rows padded to a common n, batched thin SVD.
    groups: list of index arrays (rows of X); folds: fold id per row of X (0..K-1)."""

    def __init__(self, X: torch.Tensor, groups, folds, K=5, rel_tol=1e-10):
        dev = X.device
        self.items = []
        for gi, rows in enumerate(groups):
            rows = np.asarray(rows)
            for k in range(K):
                self.items.append((gi, k, rows[folds[rows] != k], rows[folds[rows] == k]))
        B = len(self.items)
        n = max(len(it[2]) for it in self.items)
        d = X.shape[1]
        Z = torch.zeros((B, n, d), dtype=DT, device=dev)
        self.mask = torch.zeros((B, n), dtype=DT, device=dev)
        self.Zval = []
        for b, (_, _, fi, vi) in enumerate(self.items):
            xf = X[fi]
            mean, scale = standardize(xf)
            Z[b, :len(fi)] = (xf - mean) / scale
            self.mask[b, :len(fi)] = 1
            self.Zval.append((X[vi] - mean) / scale)
        U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
        keep = S > S[:, :1] * rel_tol
        self.S = S * keep
        self.U = U * keep[:, None, :]
        self.P = [self.Zval[b] @ Vh[b].T for b in range(B)]
        self.n = n
        del Z, U, Vh

    def pad_y(self, y: np.ndarray):
        out = torch.zeros(self.mask.shape, dtype=DT, device=self.mask.device)
        for b, (_, _, fi, _) in enumerate(self.items):
            out[b, :len(fi)] = torch.as_tensor(y[fi], dtype=DT, device=out.device)
        return out


def batched_logistic(F, y, m, C, max_iter=100, tol=1e-12):
    """Batched exact L2 logistic (same objective/solver logic as _newton_logistic) for B independent problems.
    F (B,n,r), y (B,n), m (B,n) row mask, C (B,). Returns beta (B,r+1) [coef..., intercept], converged (B,)."""
    B, n, r = F.shape
    dev = F.device
    xa = torch.cat([F, m[..., None]], 2)
    reg = torch.ones(r + 1, dtype=DT, device=dev)
    reg[-1] = 0
    Cb = C[:, None]
    nb = m.sum(1)
    beta = torch.zeros((B, r + 1), dtype=DT, device=dev)

    def obj(bt):
        eta = torch.einsum('bnr,br->bn', xa, bt)
        f = (Cb * (m * (torch.nn.functional.softplus(eta) - y * eta))).sum(1) + 0.5 * (reg * bt.square()).sum(1)
        return f, eta

    f, eta = obj(beta)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    eye = torch.eye(r + 1, dtype=DT, device=dev)
    for it in range(max_iter + 1):
        p = torch.sigmoid(eta)
        g = Cb * torch.einsum('bnr,bn->br', xa, m * (p - y)) + reg * beta
        ginf = g.abs().amax(1) / (C * nb)
        done = done | (ginf <= tol)
        if bool(done.all()) or it == max_iter:
            break
        wts = Cb * m * p * torch.sigmoid(-eta)
        h = torch.diag_embed(reg.expand(B, -1)) + torch.einsum('bnr,bn,bns->brs', xa, wts, xa)
        L, bad = torch.linalg.cholesky_ex(h)
        if bool((bad != 0).any()):
            jit = torch.clamp(1e-12 * h.diagonal(dim1=1, dim2=2).mean(1), min=1e-12)
            L = torch.linalg.cholesky(h + jit[:, None, None] * eye)
        step = -torch.cholesky_solve(g[..., None], L)[..., 0]
        step = step * (~done)[:, None]
        gd = (g * step).sum(1)
        t = torch.ones(B, dtype=DT, device=dev)
        acc = done.clone()
        fn_acc, eta_acc = f.clone(), eta.clone()
        for _ in range(45):
            fn, etan = obj(beta + t[:, None] * step)
            ok = (~acc) & ((fn <= f + 1e-4 * t * gd) | ((t == 1) & (-gd <= 1e-12 * torch.clamp(f.abs(), min=1.0))))
            fn_acc = torch.where(ok, fn, fn_acc)
            eta_acc = torch.where(ok[:, None], etan, eta_acc)
            beta = torch.where(ok[:, None], beta + t[:, None] * step, beta)
            acc = acc | ok
            if bool(acc.all()):
                break
            t = torch.where(acc, t, t * 0.5)
        stalled = ~acc
        done = done | stalled
        f, eta = fn_acc, eta_acc
    return beta, done


def cv_logistic(fd: FoldDesigns, y: np.ndarray, Cs, group_of_item=None):
    """Returns aucs (n_groups, n_C, K) of fold-wise AUROC for every C; all (group, fold, C) solved in one batch."""
    A = len(Cs)
    U, S = fd.U, fd.S
    F = (U * S[:, None, :])
    B = F.shape[0]
    Fr = F.repeat_interleave(A, 0)
    yr = fd.pad_y(y).repeat_interleave(A, 0)
    mr = fd.mask.repeat_interleave(A, 0)
    Cr = torch.as_tensor(np.tile(np.asarray(Cs, float), B), dtype=DT, device=F.device)
    beta, _ = batched_logistic(Fr, yr, mr, Cr)
    beta = beta.reshape(B, A, -1)
    ng = max(it[0] for it in fd.items) + 1
    K = max(it[1] for it in fd.items) + 1
    aucs = np.full((ng, A, K), np.nan)
    for b, (gi, k, _, vi) in enumerate(fd.items):
        dec = fd.P[b] @ beta[b, :, :-1].T + beta[b, :, -1][None, :]
        pv = torch.sigmoid(dec).cpu().numpy()
        for j in range(A):
            aucs[gi, j, k] = auroc(y[vi], pv[:, j])
    return aucs


def cv_ridge(fd: FoldDesigns, y: np.ndarray, alphas):
    """Pooled out-of-fold R^2 per (group, alpha): returns (n_groups, n_alpha)."""
    a = torch.as_tensor(np.asarray(alphas, float), dtype=DT, device=fd.S.device)
    ng = max(it[0] for it in fd.items) + 1
    oof = {}
    for b, (gi, k, fi, vi) in enumerate(fd.items):
        yf = torch.as_tensor(y[fi], dtype=DT, device=a.device)
        ym = yf.mean()
        Uty = fd.U[b, :len(fi)].T @ (yf - ym)
        S = fd.S[b]
        filt = torch.where(S[:, None] > 0, S[:, None] / (S[:, None] ** 2 + a[None, :]), torch.zeros_like(S[:, None] * a[None, :]))
        pred = fd.P[b] @ (filt * Uty[:, None]) + ym
        oof.setdefault(gi, []).append((vi, pred.cpu().numpy()))
    out = np.full((ng, len(alphas)), np.nan)
    for gi, parts in oof.items():
        idx = np.concatenate([p[0] for p in parts])
        pr = np.concatenate([p[1] for p in parts], 0)
        out[gi] = [r2(y[idx], pr[:, j]) for j in range(len(alphas))]
    return out


def _linear_init(gen, fan_in, fan_out, dev):
    bound = 1.0 / math.sqrt(fan_in)
    W = (torch.rand((fan_in, fan_out), generator=gen, dtype=torch.float32) * 2 - 1) * bound
    b = (torch.rand((fan_out,), generator=gen, dtype=torch.float32) * 2 - 1) * bound
    return W.to(dev), b.to(dev)


def train_mlp_batched(X: torch.Tensor, fit_sets, eval_sets, y: np.ndarray, seeds, epochs, lr=1e-3, wd=1e-2, batch=64):
    """B independent MLPs D-256-64-1 (ReLU, BCE, AdamW) trained simultaneously with batched matmuls.
    Model b: standardise on X[fit_sets[b]], own seed (init + shuffling), evaluated on X[eval_sets[b]] after every epoch.
    Returns list of (epochs, n_eval_b) fp64 probability tensors and per-model state dicts (CPU)."""
    dev = X.device
    B = len(fit_sets)
    D = X.shape[1]
    Zf, Ze, Y, NM = [], [], [], []
    stats = []
    for b in range(B):
        mean, scale = standardize(X[fit_sets[b]])
        stats.append((mean, scale))
        Zf.append(((X[fit_sets[b]] - mean) / scale).float())
        Ze.append(((X[eval_sets[b]] - mean) / scale).float())
        Y.append(torch.as_tensor(y[fit_sets[b]], dtype=torch.float32, device=dev))
    nmax = max(len(z) for z in Zf)
    Zp = torch.zeros((B, nmax, D), device=dev)
    Yp = torch.zeros((B, nmax), device=dev)
    for b in range(B):
        Zp[b, :len(Zf[b])] = Zf[b]
        Yp[b, :len(Zf[b])] = Y[b]
    ns = torch.as_tensor([len(z) for z in Zf], device=dev)
    params = {k: [] for k in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']}
    gens = []
    for b in range(B):
        g = torch.Generator(device='cpu').manual_seed(int(seeds[b]))
        gens.append(g)
        for (Wk, bk), (fi, fo) in zip([('W1', 'b1'), ('W2', 'b2'), ('W3', 'b3')], [(D, 256), (256, 64), (64, 1)]):
            W, bb = _linear_init(g, fi, fo, dev)
            params[Wk].append(W); params[bk].append(bb)
    P = {k: torch.stack(v).requires_grad_(True) for k, v in params.items()}
    opt = torch.optim.AdamW(list(P.values()), lr=lr, weight_decay=wd)

    def fwd(Zb):
        h = torch.relu(torch.baddbmm(P['b1'][:, None, :], Zb, P['W1']))
        h = torch.relu(torch.baddbmm(P['b2'][:, None, :], h, P['W2']))
        return torch.baddbmm(P['b3'][:, None, :], h, P['W3'])[..., 0]

    nb = (nmax + batch - 1) // batch
    hist = [[] for _ in range(B)]
    ar = torch.arange(nmax, device=dev)
    for ep in range(epochs):
        keys = torch.stack([torch.rand(nmax, generator=gens[b]) for b in range(B)]).to(dev)
        keys = keys + (ar[None, :] >= ns[:, None]).float() * 2.0
        perm = keys.argsort(1)
        for s in range(nb):
            idx = perm[:, s * batch:(s + 1) * batch]
            valid = (idx < ns[:, None]).float()
            if valid.sum() == 0:
                continue
            Zb = torch.gather(Zp, 1, idx[..., None].expand(-1, -1, D))
            Yb = torch.gather(Yp, 1, idx)
            logit = fwd(Zb)
            l = torch.nn.functional.binary_cross_entropy_with_logits(logit, Yb, reduction='none')
            loss = ((l * valid).sum(1) / valid.sum(1).clamp_min(1)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            for b in range(B):
                h = torch.relu(Ze[b] @ P['W1'][b] + P['b1'][b])
                h = torch.relu(h @ P['W2'][b] + P['b2'][b])
                hist[b].append(torch.sigmoid(h @ P['W3'][b] + P['b3'][b])[:, 0].double())
    states = []
    for b in range(B):
        st = {k: v[b].detach().cpu().clone() for k, v in P.items()}
        st['_scaler_mean'] = stats[b][0].cpu(); st['_scaler_scale'] = stats[b][1].cpu()
        st['_layout'] = 'h1=relu(z@W1+b1); h2=relu(h1@W2+b2); logit=h2@W3+b3; z=(x-mean)/scale'
        states.append(st)
    return [torch.stack(h) for h in hist], states
