"""Allocation-free estimates and stage diagnostics for bounded fit batches."""
from __future__ import annotations

import json
import math

import torch

GIB = 1024 ** 3
FIT_PEAK_BYTES = 62 * GIB
WORKSPACE_RESERVE_BYTES = 4 * GIB


def move_probe_state(probe, device):
    """Move fit state, including probes from a training module imported earlier.

    Batched training is lazily imported by workers. Keep this helper independent
    of new FittedProbe methods so an already loaded older class remains usable.
    """
    device = torch.device(device)
    probe.device = probe.preprocessor.device = device
    for name in ("mean", "scale", "components", "pca_mean"):
        value = getattr(probe.preprocessor, name)
        if value is not None:
            setattr(probe.preprocessor, name, value.to(device))
    if probe.model is not None:
        probe.model.to(device)
    if probe.beta is not None:
        probe.beta = probe.beta.to(device)
    return probe


def memory_stage(stage, device, **details):
    device = torch.device(device)
    if device.type != "cuda":
        return
    free, total = torch.cuda.mem_get_info(device)
    print("[fit_memory] " + json.dumps(dict(stage=stage, device=str(device),
        allocated_bytes=torch.cuda.memory_allocated(device),
        reserved_bytes=torch.cuda.memory_reserved(device),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        driver_free_bytes=free, device_total_bytes=total, **details), sort_keys=True), flush=True)


def available_fit_bytes(device):
    """Additional live tensors under both driver availability and the 62GiB cap.

    Idle allocator cache can be reclaimed; inactive split blocks cannot. Leave
    four GiB plus 20% headroom for CUDA workspaces and estimation uncertainty.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return math.inf
    free, _ = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    stats = torch.cuda.memory_stats(device)
    idle = max(0, torch.cuda.memory_reserved(device) - allocated -
               stats.get("inactive_split_bytes.all.current", 0) -
               max(0, stats.get("active_bytes.all.current", allocated) - allocated))
    usable = min(free + idle, FIT_PEAK_BYTES - allocated)
    return max(0, int(.8 * (usable - WORKSPACE_RESERVE_BYTES)))


def logistic_fit_bytes(n, d, *, history_size=20):
    return 8 * (n * (d + 1) + 12 * n + (2 * history_size + 24) * (d + 1))


def head_input_bytes(name, n, nv, time, cells, out):
    """Final optional head inputs and serial, single-source construction peak.

    Match _neural.projected_bytes: R1 stores three moments per clip; R2/B
    stores [h,delta] per temporal-cell instance; learned-position R3 uses z directly. The final
    output allocation is included in live, while transient covers the moment
    tensors or delta coexisting with that output for the largest source.
    """
    if name == "R1":
        return (n + nv) * out * 3 * 4, max(n, nv) * out * 3 * 4
    if name in {"R2", "R2B"}:
        return (n + nv) * time * cells * out * 2 * 4, max(n, nv) * time * cells * out * 4
    return 0, 0


def job_fit_bytes(job):
    """Conservative per-job live tensors and largest preparation workspace."""
    cfg, shape = job["config"], tuple(job["x_train"].shape)
    name, n, d = cfg.head.name.upper(), shape[0], shape[-1]
    nv = 0 if job.get("x_val") is None else job["x_val"].shape[0]
    r0 = name == "R0"
    count = n if r0 else math.prod(shape[:-1])
    out = min(cfg.pca_components, d, count - 1) if job.get("pca", False) else d
    cells = shape[2] if len(shape) == 4 and not r0 else 1
    time = 1 if r0 else shape[1]
    transformed = (n + nv) * time * cells * out * (8 if r0 else 4)
    preprocessing = 8 * (3 * d + (d * out + d if job.get("pca", False) else 0))
    workspace = 8 * cfg.chunk_size * math.prod(shape[1:]) * 5
    workspace = max(workspace, transformed)
    if job.get("pca", False):
        workspace += (8 * (4 * n * d + 6 * n * n) if r0 and 2 * n < d
                      else 8 * 6 * d * d)
    if r0:
        solver = n * out * 8 + logistic_fit_bytes(n, out)
        workspace = max(workspace, 8 * (4 * n * out + 6 * min(n + 1, out + 1) ** 2))
    else:
        concat = out * cells
        head = cfg.head
        if name == "R1":
            params = 3 * out * head.hidden_dim + 2 * head.hidden_dim + 1
        elif name in {"R2", "R2B"}:
            params = 2 * out * head.hidden_dim + 2 * head.hidden_dim + 1
        else:
            a, q = head.attention_dim, head.num_queries
            params = shape[1] * out + q * a + 2 * (out * a + a) + a * q * head.hidden_dim + 2 * head.hidden_dim + 1
        width = max(cfg.batch_size, cfg.chunk_size)
        solver = (10 * params * 4 + 8 * width * time * concat * 4 +
                  8 * width * time * cells * head.hidden_dim * 4)
        projected, transient = head_input_bytes(name, n, nv, time, cells, out)
        solver += projected
        workspace = max(workspace, transient)
    return transformed + preprocessing + solver, workspace


def fit_chunk_size(entries, start, max_jobs, device):
    budget = available_fit_bytes(device)
    live = workspace = count = 0
    for _, job in entries[start:start + max_jobs]:
        more, peak = job_fit_bytes(job)
        if count and live + more + max(workspace, peak) > budget:
            break
        live += more
        workspace = max(workspace, peak)
        count += 1
    return count, dict(budget_bytes=None if math.isinf(budget) else int(budget),
                       estimated_bytes=live + workspace)
