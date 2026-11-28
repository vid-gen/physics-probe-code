"""Same-GPU batched training of the R4 projection head: K (combination, seed) members with the same hidden width h are stacked into
one batched network and trained together (one bmm per step); the protocol follows, item by item,
mass_probe/material_pair/proj_head.fit_proj_head in the probe repo (git HEAD 151f3ff):

* network Linear(D,h)->GELU->Dropout(p)->Linear(h,h)->GELU->Dropout(p)->Linear(h,64)->L2; initialization = for every member,
  torch.manual_seed(seed) and then proj_head._build_network on CPU (initial weights bitwise identical to the original implementation);
* SupCon (L_out, tau=0.1, anchors without positives skipped); AdamW (beta=(0.9,0.999), eps=1e-8, lr 1e-3 cosine-decayed to 1e-5, 3000 steps,
  wd applied to all parameters); per-member gradient-norm clipping 1.0; batch 256 = per-seed numpy default_rng(seed) reshuffle every epoch, drop_last;
* val pair-cosine AUROC every 50 steps (eval mode), best updated only on strict improvement; 10 checks without improvement -> early stop
  of that member (frozen, no more updates), finally rolled back to the best; the val AUROC of the untrained network is only recorded (val_auroc_init).
Differences from the original implementation are only the floating-point reduction order and the dropout random stream (for p>0);
members with p=0 should approximately match the original implementation.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as Fn

from mass_probe.material_pair import proj_head as PH
from mass_probe.v2_fair.readout import material as MT

_CHUNK = 8192


def _cos_lr(step: int) -> float:
    return PH._cos_lr(step)


def _forward(params, x, ps, train: bool, gen=None):
    """x: [K,B,D] or [B,D] (shared input). Returns L2-normalized [K,B,64]."""
    W1, b1, W2, b2, W3, b3 = params
    if x.dim() == 2:
        h = torch.einsum("bd,khd->kbh", x, W1) + b1[:, None, :]
    else:
        h = torch.baddbmm(b1[:, None, :], x, W1.transpose(1, 2))
    h = Fn.gelu(h)
    if train and ps.max() > 0:
        keep = (1.0 - ps)[:, None, None]
        m = (torch.rand(h.shape, device=h.device, generator=gen) < keep).to(h.dtype) / keep
        h = h * m
    h = Fn.gelu(torch.baddbmm(b2[:, None, :], h, W2.transpose(1, 2)))
    if train and ps.max() > 0:
        m = (torch.rand(h.shape, device=h.device, generator=gen) < keep).to(h.dtype) / keep
        h = h * m
    z = torch.baddbmm(b3[:, None, :], h, W3.transpose(1, 2))
    return Fn.normalize(z, p=2, dim=2, eps=1e-12)


def _supcon(z, lab, tau=PH.TAU):
    """z [K,B,d], lab [K,B]; mean L_out per member, returns [K]."""
    K, B, _ = z.shape
    logits = torch.bmm(z, z.transpose(1, 2)) / tau
    eye = torch.eye(B, dtype=torch.bool, device=z.device)[None]
    logits = logits.masked_fill(eye, float("-inf"))
    logp = logits - torch.logsumexp(logits, dim=2, keepdim=True)
    pos = (lab[:, :, None] == lab[:, None, :]) & ~eye
    npos = pos.sum(dim=2)
    has = npos > 0
    logp = logp.masked_fill(~pos, 0.0)
    per = -logp.sum(dim=2) / npos.clamp(min=1).to(z.dtype)
    per = torch.where(has, per, torch.zeros_like(per))
    return per.sum(dim=1) / has.sum(dim=1).clamp(min=1).to(z.dtype)


def _embed(params, X, ps):
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], _CHUNK):
            out.append(_forward(params, X[i:i + _CHUNK], ps, train=False))
    return torch.cat(out, dim=1)


def fit_group(Xtr: np.ndarray, mats: Sequence[Any], Xv: np.ndarray, via: np.ndarray, vib: np.ndarray,
              yv: np.ndarray, members: List[Dict[str, Any]], device: str = "cuda") -> List[Dict[str, Any]]:
    """members: [{"h":, "p":, "wd":, "seed":}], h must be identical. Returns per member {"params": best parameters (CPU), "diag": ...}."""
    hs = {int(m["h"]) for m in members}
    assert len(hs) == 1, hs
    h = hs.pop()
    K = len(members)
    N, D = Xtr.shape
    classes, lab = np.unique(np.asarray(list(mats)), return_inverse=True)
    t0 = time.time()
    per = []
    for m in members:
        torch.manual_seed(int(m["seed"]))
        net = PH._build_network(D, "R4", h, float(m["p"]))
        per.append([net[0].weight, net[0].bias, net[3].weight, net[3].bias, net[6].weight, net[6].bias])
    params = [torch.stack([p[i].detach() for p in per]).to(device).contiguous().requires_grad_(True) for i in range(6)]
    del per
    ps = torch.tensor([float(m["p"]) for m in members], device=device)
    wds = torch.tensor([float(m["wd"]) for m in members], device=device)
    exp_avg = [torch.zeros_like(p) for p in params]
    exp_sq = [torch.zeros_like(p) for p in params]
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32)).to(device)
    labt = torch.from_numpy(lab.astype(np.int64)).to(device)
    Xvt = torch.from_numpy(np.ascontiguousarray(Xv, dtype=np.float32)).to(device)
    via_t = torch.from_numpy(np.asarray(via, np.int64)).to(device)
    vib_t = torch.from_numpy(np.asarray(vib, np.int64)).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(members[0]["seed"]) * 7919 + K)
    bs = min(PH.BATCH_SIZE, N)
    drop_last = N >= PH.BATCH_SIZE
    seeds = sorted({int(m["seed"]) for m in members})

    def batches(seed):
        rng = np.random.default_rng(seed)
        while True:
            perm = rng.permutation(N)
            stop = (N // bs) * bs if drop_last else N
            for i in range(0, stop, bs):
                yield perm[i:i + bs]

    gens = {s: batches(s) for s in seeds}

    def val_aucs() -> List[float]:
        E = _embed(params, Xvt, ps)
        s = (E[:, via_t] * E[:, vib_t]).sum(dim=2).double().cpu().numpy()
        return [MT.auroc(yv, s[k]) for k in range(K)]

    active = np.ones(K, dtype=bool)
    best_auc = np.full(K, -np.inf)
    best_step = np.zeros(K, dtype=int)
    since = np.zeros(K, dtype=int)
    stop_step = np.full(K, PH.MAX_STEPS)
    early = np.zeros(K, dtype=bool)
    best = [p.detach().clone() for p in params]
    curves: List[List[Dict[str, float]]] = [[] for _ in range(K)]
    loss_acc = []
    init_auc = val_aucs()
    seed_of = [int(m["seed"]) for m in members]
    for step in range(PH.MAX_STEPS):
        lr = _cos_lr(step)
        cur = {s: torch.from_numpy(next(gens[s])) for s in seeds}
        idx = torch.stack([cur[s] for s in seed_of]).to(device)
        z = _forward(params, Xt[idx], ps, train=True, gen=gen)
        loss_k = _supcon(z, labt[idx])
        for p in params:
            p.grad = None
        loss_k.sum().backward()
        with torch.no_grad():
            g2 = sum((p.grad.reshape(K, -1) ** 2).sum(dim=1) for p in params)
            coef = torch.clamp(PH.GRAD_CLIP / (g2.sqrt() + 1e-6), max=1.0)
            act = torch.from_numpy(active.astype(np.float32)).to(device)
            lr_k = lr * act
            t = step + 1
            for p, ma, va in zip(params, exp_avg, exp_sq):
                shp = (K,) + (1,) * (p.dim() - 1)
                g = p.grad * coef.view(shp)
                p.mul_(1.0 - (lr_k * wds).view(shp))
                ma.mul_(b1c).add_(g, alpha=1 - b1c)
                va.mul_(b2c).addcmul_(g, g, value=1 - b2c)
                denom = (va.sqrt() / np.sqrt(1 - b2c ** t)).add_(eps)
                p.sub_(ma / denom * (lr_k / (1 - b1c ** t)).view(shp))
        loss_acc.append(loss_k.detach())
        done = step + 1
        if done % PH.EVAL_EVERY == 0:
            aucs = val_aucs()
            lmean = torch.stack(loss_acc).mean(dim=0).cpu().numpy()
            loss_acc = []
            for k in range(K):
                if not active[k]:
                    continue
                curves[k].append({"step": done, "val_auroc": float(aucs[k]), "train_loss": float(lmean[k]), "lr": float(lr)})
                a = aucs[k] if np.isfinite(aucs[k]) else -np.inf
                if a > best_auc[k]:
                    best_auc[k], best_step[k], since[k] = a, done, 0
                    with torch.no_grad():
                        for bp, p in zip(best, params):
                            bp[k].copy_(p[k])
                else:
                    since[k] += 1
                    if since[k] >= PH.PATIENCE:
                        active[k], stop_step[k], early[k] = False, done, True
            if not active.any():
                break
    dt = time.time() - t0
    out = []
    for k, m in enumerate(members):
        out.append({"params": [bp[k].detach().cpu().clone() for bp in best],
                    "diag": {"head": "R4", "cfg": {"head": "R4", "h": h, "p": float(m["p"]), "wd": float(m["wd"])},
                             "seed": int(m["seed"]), "device": device, "best_step": int(best_step[k]),
                             "stop_step": int(stop_step[k]), "early_stopped": bool(early[k]),
                             "best_val_auroc": float(best_auc[k]) if np.isfinite(best_auc[k]) else float("nan"),
                             "train_time_s": float(dt / K), "group_time_s": float(dt), "group_size": K,
                             "n_train": int(N), "n_train_classes": int(classes.size),
                             "val_auroc_init": float(init_auc[k]), "val_curve": curves[k],
                             "impl": "batched_head.fit_group"}})
    out_params = best
    del params, exp_avg, exp_sq, Xt, Xvt, out_params
    return out


def score_pairs(params_cpu, X: np.ndarray, ia: np.ndarray, ib: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Single member: cos(g(X[ia]), g(X[ib])), float64."""
    ia = np.asarray(ia, np.int64)
    ib = np.asarray(ib, np.int64)
    uniq, inv = np.unique(np.concatenate([ia, ib]), return_inverse=True)
    P = [p.to(device)[None] for p in params_cpu]
    Xt = torch.from_numpy(np.ascontiguousarray(X[uniq], dtype=np.float32)).to(device)
    E = _embed(P, Xt, torch.zeros(1, device=device))[0].double().cpu().numpy()
    return np.sum(E[inv[:ia.size]] * E[inv[ia.size:]], axis=1)


def to_state_dict(params_cpu) -> Dict[str, torch.Tensor]:
    names = ["0.weight", "0.bias", "3.weight", "3.bias", "6.weight", "6.bias"]
    return {n: p for n, p in zip(names, params_cpu)}
