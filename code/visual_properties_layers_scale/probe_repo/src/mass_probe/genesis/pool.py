"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import numpy as np



def time_groups_uniform(frames: int, tubelet: int) -> list[list[int]]:
    """(Original non-English docstring omitted in the public release.)"""
    assert frames % tubelet == 0, (frames, tubelet)
    return [list(range(i, i + tubelet)) for i in range(0, frames, tubelet)]


def time_groups_wan(frames: int) -> list[list[int]]:
    """(Original non-English docstring omitted in the public release.)"""
    assert (frames - 1) % 4 == 0, f'Wan-type models require 4k+1 frames, got {frames}'
    return [[0]] + [list(range(4 * f - 3, 4 * f + 1)) for f in range(1, (frames - 1) // 4 + 1)]


def delta_split_halves(t_latent: int) -> tuple[list[int], list[int]]:
    """(Original non-English docstring omitted in the public release.)"""
    h = t_latent // 2
    return list(range(h)), list(range(h, t_latent))


def delta_split_wan(t_latent: int) -> tuple[list[int], list[int]]:
    """(Original non-English docstring omitted in the public release.)"""
    k = t_latent - 1
    assert k >= 2 and k % 2 == 0, t_latent
    return list(range(1, 1 + k // 2)), list(range(1 + k // 2, t_latent))



def mask_weights(m, grid_hw: tuple[int, int], time_groups: list[list[int]]):
    """(Original non-English docstring omitted in the public release.)"""
    import torch
    import torch.nn.functional as F
    m = torch.as_tensor(m).float()
    assert m.ndim == 3, m.shape
    T, S1, S2 = m.shape
    H, W = grid_hw
    assert S1 % H == 0 and S2 % W == 0, f'mask {S1}x{S2} is not divisible by the token grid {H}x{W}'
    flat = sorted(i for g in time_groups for i in g)
    assert flat == list(range(T)), f'time groups must cover exactly 0..{T-1}'
    ph, pw = S1 // H, S2 // W
    out = []
    lengths = {len(g) for g in time_groups}
    contiguous = all(g == list(range(g[0], g[0] + len(g))) for g in time_groups)
    if len(lengths) == 1 and contiguous:
        t = lengths.pop()
        return F.avg_pool3d(m[None, None], (t, ph, pw), (t, ph, pw))[0, 0]
    for g in time_groups:
        sub = m[g]
        out.append(F.avg_pool3d(sub[None, None], (len(g), ph, pw), (len(g), ph, pw))[0, 0, 0])
    return torch.stack(out)



def pool_tokens(z, w, delta_split=None, valid=None) -> dict[str, np.ndarray]:
    """(Original non-English docstring omitted in the public release.)"""
    import torch
    w = torch.as_tensor(w).float()
    T = w.shape[0]
    zt = torch.as_tensor(z)
    w = w.to(zt.device)
    D = zt.shape[-1]
    zt = zt.float().reshape(T, -1, D)
    tw = w.reshape(T, -1)
    assert tw.shape[1] == zt.shape[1], f'token count mismatch: z {tuple(zt.shape)} vs w {tuple(tw.shape)}'
    total = tw.sum()
    assert total > 0, 'sum(w)=0: target mask is empty on the token grid'
    flat_z, flat_w = zt.reshape(-1, D), tw.reshape(-1)
    target = (flat_z * flat_w[:, None]).sum(0) / flat_w.sum()
    if valid is None:
        glob = flat_z.mean(0)
    else:
        v = torch.as_tensor(valid).to(zt.device).reshape(-1).bool()
        glob = flat_z[v].mean(0)
    early_ids, late_ids = delta_split if delta_split is not None else delta_split_halves(T)
    e_w, l_w = tw[early_ids], tw[late_ids]
    assert e_w.sum() > 0 and l_w.sum() > 0, 'delta: first or second half has sum(w)=0'
    early = (zt[early_ids] * e_w[:, :, None]).sum((0, 1)) / e_w.sum()
    late = (zt[late_ids] * l_w[:, :, None]).sum((0, 1)) / l_w.sum()
    out = dict(target=target, glob=glob, delta=late - early)
    res = {k if k != 'glob' else 'global': v.detach().float().cpu().numpy() for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in res.values()), 'pooled result contains non-finite values'
    return res


def pool_framewise(z, w2d, valid=None) -> dict[str, np.ndarray]:
    """(Original non-English docstring omitted in the public release.)"""
    import torch
    zt = torch.as_tensor(z).float()
    T, D = zt.shape[0], zt.shape[-1]
    zt = zt.reshape(T, -1, D)
    w = torch.as_tensor(w2d).float().to(zt.device).reshape(T, -1)
    assert (w.sum(1) > 0).all(), 'some frame has sum(w)=0'
    per = (zt * w[:, :, None]).sum(1) / w.sum(1)[:, None]
    h = T // 2
    if valid is None:
        glob = zt.reshape(-1, D).mean(0)
    else:
        glob = zt.reshape(-1, D)[torch.as_tensor(valid).to(zt.device).reshape(-1).bool()].mean(0)
    res = dict(target=per.mean(0), delta=per[h:].mean(0) - per[:h].mean(0))
    res['global'] = glob
    return {k: v.detach().float().cpu().numpy() for k, v in res.items()}


class LayerPooler:
    """(Original non-English docstring omitted in the public release.)"""

    def __init__(self, w, delta_split=None, valid=None):
        self.w, self.delta_split, self.valid = w, delta_split, valid
        self.values = {'target': [], 'global': [], 'delta': []}

    def add(self, z):
        r = pool_tokens(z, self.w, self.delta_split, self.valid)
        for k in self.values:
            self.values[k].append(r[k])

    def hook(self, to_grid=None):
        def fn(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            self.add(to_grid(out) if to_grid is not None else out[0])
        return fn

    def result(self) -> dict[str, np.ndarray]:
        return {k: np.stack(v).astype('float32') for k, v in self.values.items()}

    def reset(self):
        for k in self.values:
            self.values[k] = []
