#!/usr/bin/env python
"""lbfgs_batched.py -- sync-free batched L-BFGS with exact line search for many independent
L2-regularised logistic-regression (binary) / softmax (multiclass) problems on one GPU.

Why (see outputs/logs/results_probe_A_exec.log, 07:44-07:52): GPU 0 is shared with another
attentive-probe training. Under that time-slicing every torch.optim.LBFGS iteration of a single small
fit costs 13-18 ms (the strong-Wolfe line search synchronises several times per iteration), i.e.
2.5-5.5 s per fit and > 5 h for stage A; running several processes does not help (throughput is flat,
measured), and stacking problems into ONE torch LBFGS call does not converge jointly (measured).
This solver keeps the problems independent (per-problem L-BFGS memory, per-problem step size) but
runs them as one batch of tensor ops with only a periodic synchronisation.

Objective (per problem g; identical to run_probe_A.fit_binary / fit_softmax == probe_fixed.py):
  binary     : F_g(w,b) = (1/M_g) sum_m softplus(-y_m (x_m.w + b)) + ||w||^2 / (2 C_g M_g)
  multiclass : F_g(W,b) = (1/M_g) sum_m CE(softmax(W x_m + b), y_m) + ||W||^2 / (2 C_g M_g)
  (intercept not penalised; rows m >= M_g are padding with weight 0).
Algorithm: L-BFGS two-loop recursion (history 20, per problem; a pair is stored only if s.y > 1e-10*|s||y|),
initial H0 = (s.y / y.y) I, first direction -g / max|g|; EXACT line search along the direction
(phi(t) is strictly convex; safeguarded 1-D Newton / bisection on phi'(t) using z = Xw+b and Xd, so no
extra pass over X), zero init. Stops when every problem has max|grad| <= tol (default 1e-6, the
tolerance_grad of the torch LBFGS used before) or max_iter; converged := max|grad| <= 1e-4 (same
certificate as before). The final gradient / objective are recomputed from scratch (fresh z = Xw+b).
"""
import numpy as np

GTOL_CONV = 1e-4


def _dot(aw, ab, bw, bb):
    """per-problem inner product of (w-part [G,...], b-part [G,...])."""
    red_w = tuple(range(1, aw.dim()))
    red_b = tuple(range(1, ab.dim())) if ab.dim() > 1 else None
    s = (aw * bw).sum(red_w)
    s = s + ((ab * bb).sum(red_b) if red_b else ab * bb)
    return s


class _Hist:
    def __init__(self, G, wshape, bshape, m, dev, dt):
        import torch
        self.m = m
        self.Sw = torch.zeros((m, G) + wshape, device=dev, dtype=dt)
        self.Sb = torch.zeros((m, G) + bshape, device=dev, dtype=dt)
        self.Yw = torch.zeros_like(self.Sw)
        self.Yb = torch.zeros_like(self.Sb)
        self.rho = torch.zeros(m, G, device=dev, dtype=dt)
        self.gamma = torch.ones(G, device=dev, dtype=dt)
        self.have = torch.zeros(G, dtype=torch.bool, device=dev)
        self.k = 0

    def push(self, sw, sb, yw, yb):
        import torch
        sy = _dot(sw, sb, yw, yb)
        yy = _dot(yw, yb, yw, yb)
        ss = _dot(sw, sb, sw, sb)
        ok = sy > 1e-10 * torch.sqrt(ss * yy).clamp(min=1e-300)
        i = self.k % self.m
        okf = ok.to(sw.dtype)
        shp_w = (-1,) + (1,) * (sw.dim() - 1)
        shp_b = (-1,) + (1,) * (sb.dim() - 1)
        self.Sw[i] = sw * okf.view(shp_w)
        self.Sb[i] = sb * okf.view(shp_b)
        self.Yw[i] = yw * okf.view(shp_w)
        self.Yb[i] = yb * okf.view(shp_b)
        self.rho[i] = torch.where(ok, 1.0 / sy.clamp(min=1e-300), torch.zeros_like(sy))
        self.gamma = torch.where(ok, sy / yy.clamp(min=1e-300), self.gamma)
        self.have = self.have | ok
        self.k += 1

    def direction(self, gw, gb):
        """-H g via two-loop recursion (entries with rho=0 are inert)."""
        n = min(self.k, self.m)
        order = [(self.k - 1 - j) % self.m for j in range(n)]
        qw, qb = gw.clone(), gb.clone()
        alphas = []
        shp_w = (-1,) + (1,) * (gw.dim() - 1)
        shp_b = (-1,) + (1,) * (gb.dim() - 1)
        for i in order:
            a = self.rho[i] * _dot(self.Sw[i], self.Sb[i], qw, qb)
            qw -= a.view(shp_w) * self.Yw[i]
            qb -= a.view(shp_b) * self.Yb[i]
            alphas.append(a)
        rw = self.gamma.view(shp_w) * qw
        rb = self.gamma.view(shp_b) * qb
        for i, a in zip(reversed(order), reversed(alphas)):
            bta = self.rho[i] * _dot(self.Yw[i], self.Yb[i], rw, rb)
            rw += (a - bta).view(shp_w) * self.Sw[i]
            rb += (a - bta).view(shp_b) * self.Sb[i]
        return -rw, -rb


def _bin_parts(X, w, b, y01, wts, Mg, Cs):
    import torch
    z = torch.bmm(X, w.unsqueeze(2)).squeeze(2) + b.unsqueeze(1)
    return z


def _bin_grad(X, z, w, y01, wts, Mg, Cs):
    import torch
    r = (torch.sigmoid(z) - y01) * wts
    gw = torch.bmm(r.unsqueeze(1), X).squeeze(1) / Mg.unsqueeze(1) + w / (Cs * Mg).unsqueeze(1)
    gb = r.sum(1) / Mg
    return gw, gb


def _bin_loss(z, w, y01, wts, Mg, Cs):
    import torch
    ypm = y01 * 2.0 - 1.0
    return (torch.nn.functional.softplus(-ypm * z) * wts).sum(1) / Mg + (w * w).sum(1) / (2.0 * Cs * Mg)


def fit_binary_lbfgs(X, y01, Cs, Mg=None, max_iter=1000, tol=1e-6, hist=20, check_every=10, n_ls=12):
    """X [G,M,D] fp64 (standardised per problem), y01 [G,M] {0,1}, Cs [G], Mg [G] (valid rows).
    Returns W [G,D], b [G], infos (list of dict per problem)."""
    import torch
    G, M, D = X.shape
    dev, dt = X.device, X.dtype
    Cs = torch.as_tensor(np.asarray(Cs, dtype=np.float64), device=dev, dtype=dt)
    Mg = torch.full((G,), float(M), device=dev, dtype=dt) if Mg is None else \
        torch.as_tensor(np.asarray(Mg, dtype=np.float64), device=dev, dtype=dt)
    wts = (torch.arange(M, device=dev).unsqueeze(0) < Mg.unsqueeze(1)).to(dt)
    y01 = y01.to(dt)
    w = torch.zeros(G, D, device=dev, dtype=dt)
    b = torch.zeros(G, device=dev, dtype=dt)
    z = torch.zeros(G, M, device=dev, dtype=dt)
    gw, gb = _bin_grad(X, z, w, y01, wts, Mg, Cs)
    H = _Hist(G, (D,), (), hist, dev, dt)
    active = torch.ones(G, dtype=torch.bool, device=dev)
    it_done = torch.zeros(G, dtype=torch.long, device=dev)
    n_it = 0
    reg = 1.0 / (Cs * Mg)
    for it in range(max_iter):
        if H.k == 0:
            sc = 1.0 / torch.maximum(gw.abs().amax(1), gb.abs()).clamp(min=1e-300)
            dw, db = -gw * sc.unsqueeze(1), -gb * sc
        else:
            dw, db = H.direction(gw, gb)
        gtd = _dot(gw, gb, dw, db)
        bad = ~(gtd < 0)
        if bool(bad.any()):
            sc = 1.0 / torch.maximum(gw.abs().amax(1), gb.abs()).clamp(min=1e-300)
            dw = torch.where(bad.unsqueeze(1), -gw * sc.unsqueeze(1), dw)
            db = torch.where(bad, -gb * sc, db)
        af = active.to(dt)
        dw = dw * af.unsqueeze(1)
        db = db * af
        Xd = torch.bmm(X, dw.unsqueeze(2)).squeeze(2) + db.unsqueeze(1)
        wd = (w * dw).sum(1)
        dd = (dw * dw).sum(1)
        t = torch.ones(G, device=dev, dtype=dt)
        lo = torch.zeros(G, device=dev, dtype=dt)
        hi = torch.full((G,), float("inf"), device=dev, dtype=dt)
        for _ in range(n_ls):
            s = torch.sigmoid(z + t.unsqueeze(1) * Xd)
            d1 = (((s - y01) * Xd) * wts).sum(1) / Mg + reg * (wd + t * dd)
            d2 = ((s * (1 - s) * Xd * Xd) * wts).sum(1) / Mg + reg * dd
            neg = d1 < 0
            lo = torch.where(neg, t, lo)
            hi = torch.where(neg, hi, t)
            tn = t - d1 / d2.clamp(min=1e-300)
            inside = (tn > lo) & (tn < hi)
            t = torch.where(inside, tn, torch.where(torch.isinf(hi), 2.0 * t, 0.5 * (lo + hi)))
        t = torch.where(active, t, torch.zeros_like(t))
        sw, sb = t.unsqueeze(1) * dw, t * db
        w = w + sw
        b = b + sb
        z = z + t.unsqueeze(1) * Xd
        gw2, gb2 = _bin_grad(X, z, w, y01, wts, Mg, Cs)
        H.push(sw, sb, gw2 - gw, gb2 - gb)
        gw, gb = gw2, gb2
        it_done += active.long()
        n_it = it + 1
        if (it + 1) % check_every == 0:
            gn = torch.maximum(gw.abs().amax(1), gb.abs())
            active = active & ~(gn <= tol)
            if not bool(active.any()):
                break
    z = _bin_parts(X, w, b, y01, wts, Mg, Cs)
    gw, gb = _bin_grad(X, z, w, y01, wts, Mg, Cs)
    gn = torch.maximum(gw.abs().amax(1), gb.abs()).cpu().numpy()
    loss = _bin_loss(z, w, y01, wts, Mg, Cs).cpu().numpy()
    itd = it_done.cpu().numpy()
    infos = [{"n_iter": int(itd[g]), "gnorm": float(gn[g]), "loss": float(loss[g]),
              "converged": bool(np.isfinite(loss[g]) and gn[g] <= GTOL_CONV), "solver": "lbfgs_batched"}
             for g in range(G)]
    return w, b, infos


def _mc_z(X, W, b):
    import torch
    return torch.bmm(X, W.transpose(1, 2)) + b.unsqueeze(1)


def _mc_grad(X, z, W, Y1, wts, Mg, Cs):
    import torch
    P = torch.softmax(z, dim=2)
    R = (P - Y1) * wts.unsqueeze(2)
    gW = torch.bmm(R.transpose(1, 2), X) / Mg.view(-1, 1, 1) + W / (Cs * Mg).view(-1, 1, 1)
    gb = R.sum(1) / Mg.unsqueeze(1)
    return gW, gb


def _mc_loss(z, W, Y1, wts, Mg, Cs):
    import torch
    lse = torch.logsumexp(z, dim=2)
    ce = (lse - (z * Y1).sum(2)) * wts
    return ce.sum(1) / Mg + (W * W).sum((1, 2)) / (2.0 * Cs * Mg)


def fit_softmax_lbfgs(X, y, K, Cs, Mg, max_iter=1000, tol=1e-6, hist=20, check_every=10, n_ls=12):
    """X [G,M,D], y [G,M] long, Cs [G], Mg [G]. Returns W [G,K,D], b [G,K], infos."""
    import torch
    G, M, D = X.shape
    dev, dt = X.device, X.dtype
    Cs = torch.as_tensor(np.asarray(Cs, dtype=np.float64), device=dev, dtype=dt)
    Mg = torch.as_tensor(np.asarray(Mg, dtype=np.float64), device=dev, dtype=dt)
    wts = (torch.arange(M, device=dev).unsqueeze(0) < Mg.unsqueeze(1)).to(dt)
    Y1 = torch.nn.functional.one_hot(y, K).to(dt)
    W = torch.zeros(G, K, D, device=dev, dtype=dt)
    b = torch.zeros(G, K, device=dev, dtype=dt)
    z = torch.zeros(G, M, K, device=dev, dtype=dt)
    gW, gb = _mc_grad(X, z, W, Y1, wts, Mg, Cs)
    H = _Hist(G, (K, D), (K,), hist, dev, dt)
    active = torch.ones(G, dtype=torch.bool, device=dev)
    it_done = torch.zeros(G, dtype=torch.long, device=dev)
    reg = 1.0 / (Cs * Mg)

    def gmax(gW, gb):
        return torch.maximum(gW.abs().amax((1, 2)), gb.abs().amax(1))
    for it in range(max_iter):
        if H.k == 0:
            sc = 1.0 / gmax(gW, gb).clamp(min=1e-300)
            dW, db = -gW * sc.view(-1, 1, 1), -gb * sc.view(-1, 1)
        else:
            dW, db = H.direction(gW, gb)
        gtd = _dot(gW, gb, dW, db)
        bad = ~(gtd < 0)
        if bool(bad.any()):
            sc = 1.0 / gmax(gW, gb).clamp(min=1e-300)
            dW = torch.where(bad.view(-1, 1, 1), -gW * sc.view(-1, 1, 1), dW)
            db = torch.where(bad.view(-1, 1), -gb * sc.view(-1, 1), db)
        af = active.to(dt)
        dW = dW * af.view(-1, 1, 1)
        db = db * af.view(-1, 1)
        Zd = _mc_z(X, dW, db)
        wd = (W * dW).sum((1, 2))
        dd = (dW * dW).sum((1, 2))
        t = torch.ones(G, device=dev, dtype=dt)
        lo = torch.zeros(G, device=dev, dtype=dt)
        hi = torch.full((G,), float("inf"), device=dev, dtype=dt)
        for _ in range(n_ls):
            P = torch.softmax(z + t.view(-1, 1, 1) * Zd, dim=2)
            pz = (P * Zd).sum(2)
            d1 = (((pz - (Y1 * Zd).sum(2))) * wts).sum(1) / Mg + reg * (wd + t * dd)
            d2 = (((P * Zd * Zd).sum(2) - pz * pz) * wts).sum(1) / Mg + reg * dd
            neg = d1 < 0
            lo = torch.where(neg, t, lo)
            hi = torch.where(neg, hi, t)
            tn = t - d1 / d2.clamp(min=1e-300)
            inside = (tn > lo) & (tn < hi)
            t = torch.where(inside, tn, torch.where(torch.isinf(hi), 2.0 * t, 0.5 * (lo + hi)))
        t = torch.where(active, t, torch.zeros_like(t))
        sW, sb = t.view(-1, 1, 1) * dW, t.view(-1, 1) * db
        W = W + sW
        b = b + sb
        z = z + t.view(-1, 1, 1) * Zd
        gW2, gb2 = _mc_grad(X, z, W, Y1, wts, Mg, Cs)
        H.push(sW, sb, gW2 - gW, gb2 - gb)
        gW, gb = gW2, gb2
        it_done += active.long()
        if (it + 1) % check_every == 0:
            active = active & ~(gmax(gW, gb) <= tol)
            if not bool(active.any()):
                break
    z = _mc_z(X, W, b)
    gW, gb = _mc_grad(X, z, W, Y1, wts, Mg, Cs)
    gn = gmax(gW, gb).cpu().numpy()
    loss = _mc_loss(z, W, Y1, wts, Mg, Cs).cpu().numpy()
    itd = it_done.cpu().numpy()
    infos = [{"n_iter": int(itd[g]), "gnorm": float(gn[g]), "loss": float(loss[g]),
              "converged": bool(np.isfinite(loss[g]) and gn[g] <= GTOL_CONV), "solver": "lbfgs_batched"}
             for g in range(G)]
    return W, b, infos
