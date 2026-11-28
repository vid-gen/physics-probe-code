"""Resident, bounded batches of independent fold/hyperparameter fits.

The public single-fit API remains in training.py. Jobs have its named arguments;
refit jobs use all outer-training rows for inner-selected fixed epochs.
Only same-head jobs share a functional forward, while every job has its own
normalization, initialization, row permutation, Adam state, and early stopping.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import copy
from dataclasses import replace
import math
import os
import time
import warnings

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch
from torch.func import functional_call, grad_and_value, vmap
from torch.nn import functional as F

from .heads import HeadConfig, instances, make_head, temporal_features
from .preprocess import FoldPreprocessor, check_deadline, feature_shape
from .training import FittedProbe, TrainConfig, _labels, _quad_groups, prepare_outer_refit_job
from .fit_memory import available_fit_bytes, fit_chunk_size, logistic_fit_bytes, memory_stage, move_probe_state


_STEP_CACHE = OrderedDict()
_STEP_CACHE_LIMIT = 64


def _compiled_entry(template, config, precomputed, X, params):
    key = (replace(config.head, dropout=0., l2_C=1.), precomputed, tuple(X.shape), tuple(X.stride()),
           str(X.device), X.dtype, tuple((k, tuple(p.shape)) for k, p in params.items()))
    if key in _STEP_CACHE:
        _STEP_CACHE.move_to_end(key)
        return _STEP_CACHE[key], True
    import torch._inductor.config
    torch._inductor.config.compile_threads = 1
    private = copy.deepcopy(template).to("meta").train()
    head = config.head
    name = head.name.upper()
    def forward(p, x, dropout_mask):
        if not precomputed:
            return functional_call(private, (p, {"net.2.mask": dropout_mask}), (x,))
        local = functional_call(private.net, ({k[4:]: v for k, v in p.items()}, {"2.mask": dropout_mask}), (x,)).squeeze(-1)
        if name == "R1":
            return local
        if head.pooling == "lse":
            return (torch.logsumexp(head.lse_r * local, 1) - math.log(local.shape[1])) / head.lse_r
        k = max(1, math.ceil(head.topk_fraction * local.shape[1]))
        return local.topk(k, dim=1).values.mean(1)
    vector_forward = vmap(forward, in_dims=(0, 0, 0))
    def objective(p, x, y, mask, dropout_mask):
        logits = vector_forward(p, x, dropout_mask)
        num = mask.sum(1)
        losses = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask).sum(1) / num.clamp_min(1)
        if name == "R2B":
            nj = len(x)
            qlogits, qlabels = logits.reshape(nj, -1, 4), y.reshape(nj, -1, 4)
            ordered = qlogits.gather(-1, qlabels.argsort(dim=-1, stable=True))
            rank = torch.relu(head.ranking_margin - (ordered[:, :, 2:, None] - ordered[:, :, None, :2])).mean((-1, -2))
            qmask = mask.reshape(nj, -1, 4).amin(-1)
            losses = losses + head.ranking_lambda * (rank * qmask).sum(1) / qmask.sum(1).clamp_min(1)
        return losses.sum(), losses.detach()
    derivative = grad_and_value(objective, argnums=0, has_aux=True)
    def step(p, m1, m2, steps, x, y, mask, dropout_mask, lr, wd):
        grads, (_, losses) = derivative(p, x, y, mask, dropout_mask)
        enabled = mask.sum(1) > 0
        new_steps = steps + enabled
        correction1 = 1 - .9 ** new_steps.clamp_min(1)
        correction2 = 1 - .999 ** new_steps.clamp_min(1)
        new_p, new_m1, new_m2 = {}, {}, {}
        for key, value in p.items():
            shape = (len(x),) + (1,) * (value.ndim - 1)
            e = enabled.reshape(shape)
            first = torch.where(e, .9 * m1[key] + .1 * grads[key], m1[key])
            second = torch.where(e, .999 * m2[key] + .001 * grads[key].square(), m2[key])
            update = (first / correction1.reshape(shape)) / ((second / correction2.reshape(shape)).sqrt() + 1e-8)
            updated = value * (1 - lr.reshape(shape) * wd.reshape(shape)) - lr.reshape(shape) * update
            new_p[key] = torch.where(e, updated, value).detach()
            new_m1[key], new_m2[key] = first.detach(), second.detach()
        return new_p, new_m1, new_m2, new_steps.detach(), losses
    started = time.monotonic()
    compiled = torch.compile(step, fullgraph=True, mode="default", dynamic=False)
    entry = {"function": compiled, "failed": None, "calls": 0,
             "wrapper_seconds": time.monotonic() - started, "first_call_seconds": None,
             "signature": repr(key), "mode": "default", "dynamic": False}
    _STEP_CACHE[key] = entry
    while len(_STEP_CACHE) > _STEP_CACHE_LIMIT:
        _STEP_CACHE.popitem(last=False)
    return entry, False


def _eager_step(call, config, params, m1, m2, steps, X, Y, mask, dropout_masks, lr, wd):
    """The validated fast AdamW step, used by the explicit head/refit policy."""
    for parameter in params.values():
        parameter.requires_grad_(True)
    num = mask.sum(1)
    logits = call(params, X, dropout_masks)
    losses = (F.binary_cross_entropy_with_logits(logits, Y, reduction="none") * mask).sum(1) / num.clamp_min(1)
    nj = len(X)
    if config.head.name.upper() == "R2B":
        qlogits, qlabels = logits.reshape(nj, -1, 4), Y.reshape(nj, -1, 4)
        ordered = qlogits.gather(-1, qlabels.argsort(dim=-1, stable=True))
        rank = torch.relu(config.head.ranking_margin -
            (ordered[:, :, 2:, None] - ordered[:, :, None, :2])).mean((-1, -2))
        qmask = mask.reshape(nj, -1, 4).amin(-1)
        losses = losses + config.head.ranking_lambda * (rank * qmask).sum(1) / qmask.sum(1).clamp_min(1)
    grads = torch.autograd.grad(losses.sum(), tuple(params.values()))
    enabled = num > 0
    steps += enabled
    correction1 = 1 - .9 ** steps.clamp_min(1)
    correction2 = 1 - .999 ** steps.clamp_min(1)
    for (key, p), g in zip(params.items(), grads):
        broadcast = (nj,) + (1,) * (p.ndim - 1)
        e = enabled.reshape(broadcast)
        with torch.no_grad():
            m1[key].copy_(torch.where(e, .9 * m1[key] + .1 * g, m1[key]))
            m2[key].copy_(torch.where(e, .999 * m2[key] + .001 * g.square(), m2[key]))
            update = (m1[key] / correction1.reshape(broadcast)) / ((m2[key] / correction2.reshape(broadcast)).sqrt() + 1e-8)
            new = p * (1 - lr.reshape(broadcast) * wd.reshape(broadcast)) - lr.reshape(broadcast) * update
            p.copy_(torch.where(e, new, p))
        p.requires_grad_(False)
    return params, m1, m2, steps, losses.detach()


class _MaskedDropout(torch.nn.Module):
    """A supplied Bernoulli mask makes each job's RNG stream independent."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.ones(()), persistent=False)

    def forward(self, x):
        return x * self.mask if self.training else x


_BUDGET_BASE_RESERVE = 4 * 1024 ** 3


def _allocator_budget_from_snapshot(free_bytes, reserved_bytes, allocated_bytes,
                                    inactive_split_bytes, active_bytes, *,
                                    reserve_bytes=_BUDGET_BASE_RESERVE, total_bytes=None,
                                    reuse_supported=True):
    """Conservative additional-allocation budget, without allocating a tensor.

    Driver free already accounts for external processes and non-PyTorch CUDA
    memory. Only this process's idle, releasable cache is added back. Active
    blocks awaiting other streams and inactive non-releasable splits are not
    assumed usable. Existing transform tensors are already in allocated_bytes.
    """
    free = max(0, int(free_bytes))
    reserved, allocated = max(0, int(reserved_bytes)), max(0, int(allocated_bytes))
    inactive = max(0, int(inactive_split_bytes))
    pending = max(0, int(active_bytes) - allocated)
    reusable = max(0, reserved - allocated - inactive - pending) if reuse_supported else 0
    usable = free + reusable
    if total_bytes is not None:
        usable = min(usable, max(0, int(total_bytes)))
    reserve = max(0, int(reserve_bytes))
    budget = min(24_000_000_000, int(.35 * max(0, usable - reserve)))
    return budget, {"policy": "allocator_aware_with_workspace_reserve", "driver_free_bytes": free,
        "reserved_bytes": reserved, "allocated_bytes": allocated, "inactive_split_bytes": inactive,
        "pending_active_bytes": pending, "reusable_bytes": reusable, "usable_bytes": usable,
        "workspace_reserve_bytes": reserve, "budget_bytes": budget, "cache_reuse_supported": reuse_supported}


def _head_workspace_reserve(prepared):
    """Estimate future model/state/buffer peaks without constructing random weights."""
    width = max(max(j["config"].batch_size for j in prepared), prepared[0]["config"].chunk_size)
    parameter_bytes = raw_batch_bytes = activation_bytes = attention_bytes = 0
    for job in prepared:
        head, shape = job["config"].head, job["shape"]
        d, t = job["prep"].output_dim, shape[1]
        cells = shape[2] if len(shape) == 4 else 1
        concat = d * cells
        raw_batch_bytes += width * t * concat * 4
        name = head.name.upper()
        if name == "R1":
            parameters = 3 * d * head.hidden_dim + 2 * head.hidden_dim + 1
            activation_bytes += width * head.hidden_dim * 4
        elif name in {"R2", "R2B"}:
            parameters = 2 * d * head.hidden_dim + 2 * head.hidden_dim + 1
            activation_bytes += width * t * cells * head.hidden_dim * 4
        else:
            a, q = head.attention_dim, head.num_queries
            parameters = t * d + q * a + 2 * (d * a + a) + a * q * head.hidden_dim + 2 * head.hidden_dim + 1
            activation_bytes += width * head.hidden_dim * 4
            attention_bytes += 2 * width * t * cells * a * 4
        parameter_bytes += parameters * 4
    return (_BUDGET_BASE_RESERVE + 10 * parameter_bytes + 4 * raw_batch_bytes +
            8 * activation_bytes + 4 * attention_bytes)


class _TransformCache:
    """Call-local LRU of transformed folds, retaining sources to guard id reuse.

    Cached tensors are read-only. Identity of both source and fitted training
    preprocessor is required: equal shapes or shared validation rows alone do
    not allow reuse across different training folds/PCA fits.
    """
    def __init__(self, device, *, budget_bytes=None, reserve_bytes=_BUDGET_BASE_RESERVE):
        self.budget_info = {"policy": "explicit" if budget_bytes is not None else "cpu_fixed"}
        if budget_bytes is None:
            if device.type == "cuda":
                free, total = torch.cuda.mem_get_info(device)
                stats = torch.cuda.memory_stats(device)
                names = ("reserved_bytes.all.current", "allocated_bytes.all.current",
                         "inactive_split_bytes.all.current", "active_bytes.all.current")
                supported = all(name in stats for name in names)
                budget_bytes, self.budget_info = _allocator_budget_from_snapshot(
                    free, *(stats.get(name, 0) for name in names), reserve_bytes=reserve_bytes,
                    total_bytes=total, reuse_supported=supported)
                self.budget_info["missing_stats"] = [name for name in names if name not in stats]
            else:
                budget_bytes = 64_000_000
        self.budget_bytes = max(0, int(budget_bytes))
        self.entries = OrderedDict()
        self.bytes = self.peak_bytes = self.hits = self.misses = self.evictions = 0

    def reserve_workspace(self, reserve_bytes):
        """Reuse this snapshot when sizing a head's additional inputs."""
        info = self.budget_info
        if info.get("policy") == "allocator_aware_with_workspace_reserve":
            self.budget_bytes, self.budget_info = _allocator_budget_from_snapshot(
                info["driver_free_bytes"], info["reserved_bytes"], info["allocated_bytes"],
                info["inactive_split_bytes"], info["allocated_bytes"] + info["pending_active_bytes"],
                reserve_bytes=reserve_bytes, reuse_supported=info["cache_reuse_supported"])

    def get_or_create(self, raw, prep, dtype, chunk_size, create):
        key = (id(raw), id(prep), dtype, chunk_size)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][2]
        self.misses += 1
        value = create()
        nbytes = value.numel() * value.element_size()
        if nbytes <= self.budget_bytes:
            while self.entries and self.bytes + nbytes > self.budget_bytes:
                _, (_, _, evicted) = self.entries.popitem(last=False)
                self.bytes -= evicted.numel() * evicted.element_size()
                self.evictions += 1
            self.entries[key] = (raw, prep, value)
            self.bytes += nbytes
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return value

    def summary(self):
        return {"budget_bytes": self.budget_bytes, "peak_bytes": self.peak_bytes,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "allocator_budget": self.budget_info}

    def clear(self):
        self.entries.clear()
        self.bytes = 0


def auc_tensor(labels, scores, *, _trusted=False):
    """Exact rank AUC with ties, no device-to-host transfer (one job)."""
    if not _trusted and not bool(torch.isfinite(scores).all()):
        raise ValueError("nonfinite prediction")
    order = scores.argsort(stable=True)
    score, y = scores[order], labels[order].to(torch.float64)
    n = len(score)
    positions = torch.arange(n, device=score.device, dtype=torch.long)
    first = torch.cat((torch.ones(1, device=score.device, dtype=torch.bool), score[1:] != score[:-1]))
    last = torch.cat((score[:-1] != score[1:], torch.ones(1, device=score.device, dtype=torch.bool)))
    start = torch.where(first, positions, 0).cummax(0).values
    end = torch.where(last, positions, n).flip(0).cummin(0).values.flip(0)
    ranks = (start + end + 2).to(torch.float64) / 2
    p = y.sum()
    return ((ranks * y).sum() - p * (p + 1) / 2) / (p * (n - p))


def fit_logistic_batched(designs, labels, Cs, *, max_iter=1000, gtol=1e-12, history_size=20, deadline_monotonic=None):
    """Bound additional solver tensors even for callers bypassing _fit_jobs."""
    betas, infos, start = [], [], 0
    while start < len(designs):
        budget = available_fit_bytes(designs[0].device)
        stop, nmax = start, 0
        while stop < len(designs):
            nmax = max(nmax, len(designs[stop]))
            estimate = (stop - start + 1) * logistic_fit_bytes(nmax, designs[stop].shape[1], history_size=history_size)
            if stop > start and estimate > budget:
                break
            stop += 1
        local_betas, local_infos = _fit_logistic_batched_impl(designs[start:stop], labels[start:stop], Cs[start:stop],
            max_iter=max_iter, gtol=gtol, history_size=history_size, deadline_monotonic=deadline_monotonic)
        betas.extend(local_betas)
        infos.extend(local_infos)
        start = stop
    return betas, infos


def _fit_logistic_batched_impl(designs, labels, Cs, *, max_iter=1000, gtol=1e-12, history_size=20, deadline_monotonic=None):
    """Independent fp64 L-BFGS solves of mean BCE + ||w||²/(2*C*n).

    This is precisely the original C-scaled sum objective up to a positive
    constant; the intercept is unpenalized. Padding is excluded from both the
    objective and gradient. Vector two-loop recursion and line search operate
    on all jobs together. Diagnostics expose convergence instead of silently
    accepting an iteration-limited approximation.
    """
    dev = designs[0].device
    nj, d = len(designs), designs[0].shape[1]
    if any(x.ndim != 2 or x.shape[1] != d for x in designs):
        raise ValueError("batched logistic designs need equal column dimensions")
    lengths = torch.tensor([len(x) for x in designs], device=dev, dtype=torch.float64)
    nmax = max(len(x) for x in designs)
    X = torch.zeros((nj, nmax, d + 1), device=dev, dtype=torch.float64)
    y = torch.zeros((nj, nmax), device=dev, dtype=torch.float64)
    mask = torch.zeros_like(y)
    memory_stage("solver_tensor", dev, jobs=nj, nmax=nmax, columns=d, solver_tensor_bytes=X.numel() * X.element_size())
    for j, (design, label) in enumerate(zip(designs, labels)):
        X[j, :len(design), :-1] = design
        X[j, :len(design), -1] = 1
        y[j, :len(design)] = torch.as_tensor(label, device=dev, dtype=torch.float64)
        mask[j, :len(design)] = 1
    penalty = 1 / (torch.as_tensor(Cs, device=dev, dtype=torch.float64) * lengths)
    reg = torch.ones(d + 1, device=dev, dtype=torch.float64)
    reg[-1] = 0
    def evaluate(beta):
        eta = torch.bmm(X, beta.unsqueeze(-1)).squeeze(-1)
        loss = ((F.softplus(eta) - y * eta) * mask).sum(1) / lengths
        loss = loss + penalty * (beta.square() * reg).sum(1) / 2
        gradient = torch.bmm(X.transpose(1, 2), ((eta.sigmoid() - y) * mask).unsqueeze(-1)).squeeze(-1)
        gradient = gradient / lengths[:, None] + penalty[:, None] * beta * reg
        return loss, gradient
    beta = torch.zeros((nj, d + 1), device=dev, dtype=torch.float64)
    loss, grad = evaluate(beta)
    s_hist, y_hist, rho_hist = [], [], []
    iterations = torch.zeros(nj, device=dev, dtype=torch.long)
    for _ in range(max_iter):
        check_deadline(deadline_monotonic)
        active = grad.abs().amax(1) > gtol
        if not bool(active.any()):
            break
        q, alphas = grad.clone(), []
        for s, h, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            alpha = rho * (s * q).sum(1)
            alphas.append(alpha)
            q = q - alpha[:, None] * h
        if s_hist:
            gamma = (s_hist[-1] * y_hist[-1]).sum(1) / y_hist[-1].square().sum(1).clamp_min(1e-300)
            q = q * gamma.clamp(1e-12, 1e12)[:, None]
        for s, h, rho, alpha in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            q = q + s * (alpha - rho * (h * q).sum(1))[:, None]
        direction = -q
        gd = (grad * direction).sum(1)
        direction = torch.where((gd >= 0)[:, None], -grad, direction)
        gd = (grad * direction).sum(1)
        step = torch.ones(nj, device=dev, dtype=torch.float64)
        step = torch.where(active, step, 0)
        for _ls in range(42):
            proposed = beta + step[:, None] * direction
            new_loss, new_grad = evaluate(proposed)
            accepted = new_loss <= loss + 1e-4 * step * gd
            accepted |= ((new_loss - loss).abs() <= 4 * torch.finfo(torch.float64).eps) & (gd.abs() < 1e-16)
            bad = active & ~accepted
            if not bool(bad.any()):
                break
            step = torch.where(bad, step / 2, step)
        s, h = proposed - beta, new_grad - grad
        sy = (s * h).sum(1)
        valid = active & (sy > 1e-30)
        s_hist.append(torch.where(valid[:, None], s, 0))
        y_hist.append(torch.where(valid[:, None], h, 0))
        rho_hist.append(torch.where(valid, 1 / sy.clamp_min(1e-300), 0))
        if len(s_hist) > history_size:
            s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
        beta, loss, grad = proposed, new_loss, new_grad
        iterations += active
    summary = torch.stack((iterations.to(torch.float64), grad.abs().amax(1), loss / penalty), 1).cpu().numpy()
    del evaluate, X, y, mask, s_hist, y_hist, rho_hist
    infos = []
    for j, row in enumerate(summary):
        converged = row[1] <= gtol
        if not converged:
            check_deadline(deadline_monotonic)
            from .training import _fit_logistic_active_columns
            beta_j, info = _fit_logistic_active_columns(designs[j], labels[j], C=Cs[j], row_chunk=64)
            beta[j] = beta_j
            info = dict(info, solver="lbfgs-fp64/newton-fallback", lbfgs_iterations=int(row[0]))
        else:
            info = {"n_iter": int(row[0]), "grad_inf": float(row[1]), "converged": True,
                    "stop": "gtol", "solver": "batched-lbfgs-fp64", "objective": float(row[2]),
                    "input_columns": d, "active_columns": int(torch.any(designs[j] != 0, 0).sum().cpu())}
        infos.append(info)
    return [b.clone() for b in beta], infos


def _prepared(job, device, refit, preprocess_cache, transform_cache):
    cfg = job["config"]
    if isinstance(cfg, HeadConfig):
        cfg = TrainConfig(head=cfg)
    if not isinstance(cfg, TrainConfig):
        raise TypeError("config must be TrainConfig or HeadConfig")
    check_deadline(cfg.deadline_monotonic)
    x = job["x_train"]
    shape = feature_shape(x)
    y = _labels(job["y_train"], shape[0])
    name = cfg.head.name.upper()
    epochs = job.get("epochs") if refit else None
    val = job.get("x_val")
    if not refit and (val is None or job.get("y_val") is None):
        raise ValueError("fit job requires x_val and y_val")
    if val is not None and feature_shape(val)[1:] != shape[1:]:
        raise ValueError("train and validation dimensions differ")
    groups = _quad_groups(job.get("quad_train"), y) if name == "R2B" else None
    if groups is not None and cfg.batch_size < 4:
        raise ValueError("R2b batch_size must accommodate a four-clip quad")
    prep_key = (id(x), job.get("pca", False), cfg.pca_components, name == "R0")
    if prep_key not in preprocess_cache:
        prep = FoldPreprocessor().fit(x, device=device, pca=job.get("pca", False),
            pca_components=cfg.pca_components, chunk_size=cfg.chunk_size, seed=job["seed"],
            spatial_mean=name == "R0", temporal_mean=name == "R0", deadline_monotonic=cfg.deadline_monotonic)
        preprocess_cache[prep_key] = (x, prep)
    prep = preprocess_cache[prep_key][1]
    def transform(raw):
        dtype = torch.float64 if name == "R0" else torch.float32
        return transform_cache.get_or_create(raw, prep, dtype, cfg.chunk_size,
            lambda: torch.cat([prep.transform(raw[s:s + cfg.chunk_size], dtype=dtype,
                _trusted=raw is x) for s in range(0, len(raw), cfg.chunk_size)]))
    z = transform(x)
    zv = transform(val) if val is not None else None
    return dict(config=cfg, shape=shape, y=torch.as_tensor(y, device=device, dtype=torch.float32),
        y_np=y, z=z, zv=zv, yv=None if val is None else torch.as_tensor(_labels(job["y_val"], len(val)), device=device),
        groups=groups, prep=prep, epochs=epochs, seed=int(job["seed"]), outer_refit=refit,
        outer_audit=job.get("_outer_audit"))


def _neural(prepared, device):
    first = prepared[0]
    name = first["config"].head.name.upper()
    unique_sources = {id(z): z for job in prepared for z in (job["z"], job["zv"]) if z is not None}
    input_budget_state = _TransformCache(device)
    input_budget_state.reserve_workspace(_head_workspace_reserve(prepared))
    input_budget = input_budget_state.budget_bytes
    projected_bytes = 0
    if name in {"R1", "R2", "R2B"}:
        for z in unique_sources.values():
            count = math.prod(z.shape[1:-1])
            projected_bytes += len(z) * z.shape[-1] * (3 if name == "R1" else 2 * count) * z.element_size()
    precomputed = name in {"R1", "R2", "R2B"} and projected_bytes <= input_budget
    def head_input(z):
        if not precomputed:
            return z
        if name == "R1":
            frames = instances(z)
            return torch.cat((frames.mean(1), frames.amax(1), frames.std(1, unbiased=False)), -1)
        return temporal_features(z)
    inputs = {key: head_input(z) for key, z in unique_sources.items()}
    train_inputs = [inputs[id(job["z"])] for job in prepared]
    val_inputs = [None if job["zv"] is None else inputs[id(job["zv"])] for job in prepared]
    models = []
    fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        for job in prepared:
            torch.manual_seed(job["seed"])
            dim = job["prep"].output_dim
            models.append(make_head(dim, job["config"].head, time_steps=job["shape"][1]).to(device))
        params = {k: torch.stack([dict(m.named_parameters())[k].detach() for m in models])
                  for k, _ in models[0].named_parameters()}
        template = models[0]
        template.net[2] = _MaskedDropout().to(device)
        generators = [torch.Generator(device=device).manual_seed(j["seed"]) for j in prepared]
        def forward(p, x, dropout_mask):
            if not precomputed:
                return functional_call(template, (p, {"net.2.mask": dropout_mask}), (x,))
            network_params = {key[4:]: value for key, value in p.items()}
            local = functional_call(template.net, (network_params, {"2.mask": dropout_mask}), (x,)).squeeze(-1)
            if name == "R1":
                return local
            config = first["config"].head
            if config.pooling == "lse":
                return (torch.logsumexp(config.lse_r * local, 1) - math.log(local.shape[1])) / config.lse_r
            k = max(1, math.ceil(config.topk_fraction * local.shape[1]))
            return local.topk(k, dim=1).values.mean(1)
        call = vmap(forward, in_dims=(0, 0, 0))
        nj = len(prepared)
        best = {k: p.detach().clone() for k, p in params.items()}
        m1 = {k: torch.zeros_like(p) for k, p in params.items()}
        m2 = {k: torch.zeros_like(p) for k, p in params.items()}
        steps = torch.zeros(nj, device=device)
        active = torch.ones(nj, device=device, dtype=torch.bool)
        best_auc = torch.full((nj,), -float("inf"), device=device, dtype=torch.float64)
        stale = torch.zeros(nj, device=device, dtype=torch.long)
        best_epoch = torch.zeros_like(stale)
        histories = [[] for _ in prepared]
        actual_epochs = [0] * nj
        rngs = [np.random.default_rng(j["seed"]) for j in prepared]
        lr = torch.tensor([j["config"].lr for j in prepared], device=device)
        wd = torch.tensor([j["config"].weight_decay for j in prepared], device=device)
        max_epochs = max(j["epochs"] or j["config"].max_epochs for j in prepared)
        train_width = max((j["config"].batch_size // 4) * 4 if j["groups"] is not None else j["config"].batch_size for j in prepared)
        max_width = max(train_width, first["config"].chunk_size)
        X_buffer = torch.empty((nj, max_width, *train_inputs[0].shape[1:]), device=device)
        Y_buffer = torch.empty((nj, max_width), device=device)
        mask_buffer = torch.empty_like(Y_buffer)
        use_compile = name == "R2" and first["config"].head.pooling == "lse" and first["zv"] is not None and not first["outer_refit"] and nj >= 2
        compile_info = {"mode": "default", "dynamic": False, "cache_limit": _STEP_CACHE_LIMIT,
            "enabled": use_compile,
            "policy": "compiled_multi_job_inner_R2_LSE" if use_compile else "eager_other_head_or_refit_or_single",
            "compiler_guard_cache_limit": 128, "compiler_accumulated_cache_limit": 512,
            "training_width": train_width if use_compile else "actual batch width",
            "training_padding": "fixed width with original actual-label/quad/dropout masks" if use_compile else "original fast padding",
            "calls": 0, "cache_hits": 0, "cold_calls": 0, "cold_seconds": 0.,
            "fallback_calls": 0, "fallback_errors": [], "signatures": []}
        compiled_entry = None
        initial_cache_hit = False
        if use_compile:
            compiled_entry, initial_cache_hit = _compiled_entry(
                template, first["config"], precomputed, X_buffer[:, :train_width], params)
            compile_info["signatures"].append(compiled_entry["signature"])
        limits = torch.tensor([j["epochs"] or j["config"].max_epochs for j in prepared], device=device)
        patience = torch.tensor([j["config"].patience for j in prepared], device=device)
        active_cpu = [True] * nj
        allow_fallback = os.environ.get("MASS_PROBE_COMPILE_ALLOW_FALLBACK", "0") == "1"
        for epoch in range(1, max_epochs + 1):
            for job in prepared:
                check_deadline(job["config"].deadline_monotonic)
            if not any(active_cpu):
                break
            template.train()
            all_batches = []
            for j, job in enumerate(prepared):
                cfg, groups = job["config"], job["groups"]
                if not active_cpu[j]:
                    batches = []
                elif groups is None:
                    order = rngs[j].permutation(len(job["z"]))
                    batches = [order[s:s + cfg.batch_size] for s in range(0, len(order), cfg.batch_size)]
                else:
                    order = rngs[j].permutation(len(groups))
                    per = cfg.batch_size // 4
                    batches = [np.concatenate([groups[i] for i in order[s:s + per]]) for s in range(0, len(order), per)]
                if batches:
                    uploaded = torch.as_tensor(np.concatenate(batches), device=device)
                    sizes = [len(batch) for batch in batches]
                    batches = list(uploaded.split(sizes))
                all_batches.append(batches)
            loss_sum = torch.zeros(nj, device=device)
            counts = torch.zeros(nj, device=device)
            finite = torch.ones((), device=device, dtype=torch.bool)
            for bi in range(max(map(len, all_batches))):
                for job in prepared:
                    check_deadline(job["config"].deadline_monotonic)
                width = train_width if use_compile else max(len(b[bi]) for b in all_batches if bi < len(b))
                X = X_buffer[:, :width]
                Y = Y_buffer[:, :width]
                mask = mask_buffer[:, :width]
                Y.zero_()
                mask.zero_()
                for j, batches in enumerate(all_batches):
                    n = 0
                    if bi < len(batches):
                        indices = batches[bi]
                        n = len(indices)
                        torch.index_select(train_inputs[j], 0, indices, out=X[j, :n])
                        torch.index_select(prepared[j]["y"], 0, indices, out=Y[j, :n])
                        mask[j, :n] = 1
                    if n < width:
                        X[j, n:].zero_()
                dropout_shape = (width, first["config"].head.hidden_dim)
                if first["config"].head.name.upper() in {"R2", "R2B"}:
                    dropout_shape = (width, math.prod(first["shape"][1:-1]), first["config"].head.hidden_dim)
                probability = first["config"].head.dropout
                dropout_masks = torch.ones((nj, *dropout_shape), device=device)
                if probability:
                    for j, (batches, generator) in enumerate(zip(all_batches, generators)):
                        if bi < len(batches):
                            n = len(batches[bi])
                            actual_shape = (n, *dropout_shape[1:])
                            dropout_masks[j, :n] = (torch.rand(actual_shape, generator=generator, device=device) >= probability).to(X.dtype) / (1 - probability)
                num = mask.sum(1)
                if not use_compile:
                    params, m1, m2, steps, losses = _eager_step(call, first["config"], params, m1, m2, steps, X, Y, mask, dropout_masks, lr, wd)
                else:
                    entry = compiled_entry
                    compile_info["cache_hits"] += initial_cache_hit or compile_info["calls"] > 0
                    compile_info["calls"] += 1
                    first_call = entry["calls"] == 0
                    started = time.monotonic()
                    try:
                        if entry["failed"] is not None:
                            raise RuntimeError(entry["failed"])
                        with torch._dynamo.config.patch(cache_size_limit=128, accumulated_cache_size_limit=512):
                            params, m1, m2, steps, losses = entry["function"](params, m1, m2, steps, X, Y, mask, dropout_masks, lr, wd)
                        entry["calls"] += 1
                    except Exception as error:
                        entry["calls"] += 1
                        entry["failed"] = str(error)
                        if not allow_fallback:
                            raise RuntimeError("compiled step failed; fallback disabled (set MASS_PROBE_COMPILE_ALLOW_FALLBACK=1 explicitly): " + str(error)) from error
                        compile_info["fallback_calls"] += 1
                        if entry["failed"] not in compile_info["fallback_errors"]:
                            compile_info["fallback_errors"].append(entry["failed"])
                            warnings.warn("Explicit compiled-step fallback to eager: " + entry["failed"], RuntimeWarning)
                        params, m1, m2, steps, losses = _eager_step(call, first["config"], params, m1, m2, steps, X, Y, mask, dropout_masks, lr, wd)
                    if first_call:
                        entry["first_call_seconds"] = time.monotonic() - started
                        compile_info["cold_calls"] += 1
                        compile_info["cold_seconds"] += entry["first_call_seconds"] + entry["wrapper_seconds"]
                finite.logical_and_(torch.isfinite(losses).all())
                loss_sum += losses.detach() * num
                counts += num
            aucs = torch.full((nj,), float("nan"), device=device, dtype=torch.float64)
            if first["zv"] is not None:
                template.eval()
                with torch.no_grad():
                    predictions = [[] for _ in prepared]
                    val_chunk = first["config"].chunk_size
                    for start in range(0, max(len(z) for z in val_inputs), val_chunk):
                        width = min(val_chunk, max(len(z) for z in val_inputs) - start)
                        X = X_buffer[:, :width]
                        for j, job in enumerate(prepared):
                            n = min(width, max(0, len(val_inputs[j]) - start)) if active_cpu[j] else 0
                            if active_cpu[j] and n:
                                X[j, :n].copy_(val_inputs[j][start:start + n])
                            if n < width:
                                X[j, n:].zero_()
                        scores = call(params, X, torch.ones(nj, device=device))
                        finite.logical_and_(torch.isfinite(scores).all())
                        for j, job in enumerate(prepared):
                            n = min(width, max(0, len(job["zv"]) - start))
                            if active_cpu[j] and n:
                                predictions[j].append(scores[j, :n])
                    for j, job in enumerate(prepared):
                        if active_cpu[j]:
                            aucs[j] = auc_tensor(job["yv"], torch.cat(predictions[j]), _trusted=True)
                    improved = active & (aucs > best_auc + 1e-12)
                    best_auc = torch.where(improved, aucs, best_auc)
                    best_epoch = torch.where(improved, epoch, best_epoch)
                    stale = torch.where(active, torch.where(improved, 0, stale + 1), stale)
                    for k, p in params.items():
                        best[k].copy_(torch.where(improved.reshape((nj,) + (1,) * (p.ndim - 1)), p, best[k]))
            next_active = active & (epoch < limits)
            if first["zv"] is not None:
                next_active &= stale < patience
            rows = torch.stack((loss_sum / counts.clamp_min(1), aucs,
                finite.expand(nj), next_active), 1).detach().cpu().numpy()
            if not rows[0, 2]:
                raise FloatingPointError("batched training/validation produced nonfinite value")
            for j, job in enumerate(prepared):
                if active_cpu[j]:
                    actual_epochs[j] = epoch
                    row = {"epoch": epoch, "train_loss": float(rows[j, 0])}
                    if job["zv"] is not None:
                        row["val_auc"] = float(rows[j, 1])
                    histories[j].append(row)
            active = next_active
            active_cpu = rows[:, 3].astype(bool).tolist()
        chosen = best if first["zv"] is not None else params
        be, ba = best_epoch.cpu().tolist(), best_auc.cpu().tolist()
        probes = []
        for j, (job, model) in enumerate(zip(prepared, models)):
            if model is template:
                model.net[2] = torch.nn.Dropout(job["config"].head.dropout)
            model.load_state_dict({k: p[j].detach() for k, p in chosen.items()})
            model.eval()
            probe = FittedProbe(job["prep"], job["config"], device, model=model)
            probe.best_epoch = int(be[j]) if job["zv"] is not None else actual_epochs[j]
            probe.epochs, probe.history = actual_epochs[j], histories[j]
            probe.val_auc = float(ba[j]) if job["zv"] is not None else float("nan")
            probe.cache_info = {"train_bytes": job["z"].numel() * job["z"].element_size(),
                "validation_bytes": 0 if job["zv"] is None else job["zv"].numel() * job["zv"].element_size(),
                "batched_jobs": nj, "backend": "torch.func.vmap", "dropout_rng": "independent-seeded-bernoulli"}
            probe.cache_info["precomputed_head_input"] = {"enabled": precomputed,
                "budget_bytes": input_budget, "bytes": projected_bytes if precomputed else 0,
                "allocator_budget": input_budget_state.budget_info}
            probe.cache_info["compiled_step"] = dict(compile_info)
            probes.append(probe)
        return probes


@torch.no_grad()
def _scores_from_transformed(probe, transformed):
    """Public predict math using an already transformed, read-only fold."""
    if probe.model is not None:
        probe.model.eval()
    chunks = []
    for start in range(0, len(transformed), probe.config.chunk_size):
        check_deadline(probe.config.deadline_monotonic)
        z = transformed[start:start + probe.config.chunk_size]
        if probe.beta is not None:
            score = instances(z).mean(1) @ probe.beta[:-1] + probe.beta[-1]
        else:
            score, _ = probe.model(z, return_attention=True)
        chunks.append(score)
    return torch.cat(chunks).detach().cpu().numpy().astype(np.float64, copy=False)


def _fit_jobs(jobs, *, device, max_jobs, refit):
    device = torch.device(device)
    if max_jobs < 1:
        raise ValueError("max_jobs must be positive")
    if refit:
        jobs = [prepare_outer_refit_job(job) for job in jobs]
    grouped = defaultdict(list)
    for i, job in enumerate(jobs):
        cfg = job["config"]
        if isinstance(cfg, HeadConfig):
            cfg = TrainConfig(head=cfg)
        shape = feature_shape(job["x_train"])
        count = shape[0] if cfg.head.name.upper() == "R0" else math.prod(shape[:-1])
        dim = min(cfg.pca_components, shape[-1], count - 1) if job.get("pca", False) else shape[-1]
        key = ("R0", dim) if cfg.head.name.upper() == "R0" else (cfg.head, shape[1:-1], dim)
        grouped[key].append((i, dict(job, config=cfg)))
    result = [None] * len(jobs)
    preprocess_cache = {}
    transform_cache = _TransformCache(device)
    batch_execution_id = 0
    bounded_execution = False
    try:
        for entries in grouped.values():
            start = 0
            while start < len(entries):
                if entries[start][1]["config"].head.name.upper() == "R0":
                    count, estimate = fit_chunk_size(entries, start, max_jobs, device)
                else:
                    count = min(max_jobs, len(entries) - start)
                    estimate = {"policy": "original_neural_grouping", "budget_bytes": None,
                                "estimated_bytes": None}
                needs_bound = device.type == "cuda" and count < min(max_jobs, len(entries) - start)
                if needs_bound and not bounded_execution and not refit:
                    for prior_probe in result:
                        if prior_probe is not None:
                            move_probe_state(prior_probe, "cpu")
                            prior_probe.cache_info["retained_state_device"] = "cpu"
                    del prior_probe
                    count, estimate = fit_chunk_size(entries, start, max_jobs, device)
                bounded_execution |= needs_bound
                batch = entries[start:start + count]
                memory_stage("R0" if batch[0][1]["config"].head.name.upper() == "R0" else "neural",
                             device, jobs=count, start=start, **estimate)
                prepared = [_prepared(job, device, refit, preprocess_cache, transform_cache) for _, job in batch]
                memory_stage("prepared", device, jobs=count, start=start)
                if prepared[0]["config"].head.name.upper() == "R0":
                    designs = [instances(j["z"]).mean(1) for j in prepared]
                    deadlines = [j["config"].deadline_monotonic for j in prepared if j["config"].deadline_monotonic is not None]
                    betas, infos = fit_logistic_batched(designs, [j["y_np"] for j in prepared], [j["config"].head.l2_C for j in prepared],
                        deadline_monotonic=min(deadlines) if deadlines else None)
                    fitted = []
                    for job, beta, info in zip(prepared, betas, infos):
                        probe = FittedProbe(job["prep"], job["config"], device, beta=beta)
                        probe.best_epoch = probe.epochs = 1
                        probe.solver_info = info
                        if job["zv"] is not None:
                            score = instances(job["zv"]).mean(1) @ beta[:-1] + beta[-1]
                            probe.val_auc = float(auc_tensor(job["yv"], score).cpu())
                        fitted.append(probe)
                else:
                    fitted = _neural(prepared, device)
                for (i, _), probe, prepared_job in zip(batch, fitted, prepared):
                    if refit:
                        probe.outer_audit = prepared_job["outer_audit"]
                    probe.cache_info["batch_execution_id"] = batch_execution_id
                    probe.cache_info["adaptive_fit_batch"] = dict(jobs=count, **estimate)
                    if not refit:
                        probe.inner_train_scores = _scores_from_transformed(probe, prepared_job["z"])
                        probe.inner_valid_scores = _scores_from_transformed(probe, prepared_job["zv"])
                        probe.cache_info["inner_prediction_cache"] = {
                            "kind": "numpy_float64_logits_only",
                            "bytes": probe.inner_train_scores.nbytes + probe.inner_valid_scores.nbytes}
                    result[i] = probe
                if device.type == "cuda" and not refit:
                    for probe in fitted:
                        move_probe_state(probe, "cpu")
                        probe.cache_info["retained_state_device"] = "cpu"
                batch_execution_id += 1
                start += count
                del prepared, fitted, prepared_job, probe
                if batch[0][1]["config"].head.name.upper() == "R0":
                    del designs, betas, infos, job, beta, info
                if device.type == "cuda":
                    transform_cache.clear()
                    preprocess_cache.clear()
                    torch.cuda.empty_cache()
                    memory_stage("chunk_released", device, start=start)
        summary = transform_cache.summary()
        for probe in result:
            probe.cache_info["transformed_cache"] = dict(summary)
    finally:
        transform_cache.clear()
    return result


def fit_probes_batched(jobs, *, device="cuda", max_jobs=4):
    """Fit inner-validation jobs, returning FittedProbe objects in input order."""
    return _fit_jobs(list(jobs), device=device, max_jobs=max_jobs, refit=False)


def refit_probes_batched(jobs, *, device="cuda", max_jobs=4):
    """Refit all outer-training rows using inner-selected fixed epochs.

    Neural jobs require epochs. x_val/y_val are forbidden at this boundary.
    """
    return _fit_jobs(list(jobs), device=device, max_jobs=max_jobs, refit=True)

