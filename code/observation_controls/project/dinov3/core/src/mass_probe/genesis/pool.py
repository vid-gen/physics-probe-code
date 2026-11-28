"""掩码 -> token 时空网格权重，以及 target / global / delta 三种池化（全部 fp32）。

基线做法（physics_allmodels_32x384_20260923/genesis_core/extract.py:51-62）：
  w = F.avg_pool3d(m[None,None], (2,16,16), (2,16,16)).flatten()        # 每个 tubelet token 的掩码覆盖率（不二值化）
  target = Σ w·z / Σw ;  global = z.mean(0) ;
  delta  = 后半时间 token 加权均值 − 前半（权重 tw），断言前后两半 Σw>0。
本模块是它的推广：时间分组可以是均匀 tubelet（VideoMAE/V-JEPA: 2 帧）或 Wan 类因果 VAE 分组
（latent0 ↔ 帧0，latent f ↔ 帧 4f-3..4f），每组内用 avg_pool3d 求覆盖率，组间 Σw 不归一（与基线同口径）。
"""
from __future__ import annotations

import numpy as np



def time_groups_uniform(frames: int, tubelet: int) -> list[list[int]]:
    """均匀 tubelet：[[0..t-1],[t..2t-1],...]。frames 必须整除 tubelet。"""
    assert frames % tubelet == 0, (frames, tubelet)
    return [list(range(i, i + tubelet)) for i in range(0, frames, tubelet)]


def time_groups_wan(frames: int) -> list[list[int]]:
    """Wan/WoW/Cosmos 因果 VAE（时间压缩 4，首帧单独）：latent0↔[0]，latent f↔[4f-3..4f]。frames=4k+1。"""
    assert (frames - 1) % 4 == 0, f'Wan 类要求 4k+1 帧，得到 {frames}'
    return [[0]] + [list(range(4 * f - 3, 4 * f + 1)) for f in range(1, (frames - 1) // 4 + 1)]


def delta_split_halves(t_latent: int) -> tuple[list[int], list[int]]:
    """默认前后半划分：前 T'//2 个 latent 时间步为前半，其余为后半（基线 16 tubelet -> 8/8）。"""
    h = t_latent // 2
    return list(range(h)), list(range(h, t_latent))


def delta_split_wan(t_latent: int) -> tuple[list[int], list[int]]:
    """计划 §2.1：Wan 类跳过 latent0（单帧首帧），latent 1..K 对半分。
    33 帧 -> 9 latent：前半 1–4、后半 5–8；17 帧 -> 5 latent：前半 1–2、后半 3–4。"""
    k = t_latent - 1
    assert k >= 2 and k % 2 == 0, t_latent
    return list(range(1, 1 + k // 2)), list(range(1 + k // 2, t_latent))



def mask_weights(m, grid_hw: tuple[int, int], time_groups: list[list[int]]):
    """m: (T,S,S) 掩码覆盖率（data.prepare 的输出，torch 或 numpy）。返回 torch.float32 (T',H',W')。

    每个 latent 时间组 g：w[g] = avg_pool3d(m[g], (len(g), S/H', S/W'))，即该 token 覆盖的时空块内掩码均值。
    均匀 tubelet 时与 extract.py:51 的 avg_pool3d((2,16,16)) 逐位相同（自测已核）。不二值化。
    """
    import torch
    import torch.nn.functional as F
    m = torch.as_tensor(m).float()
    assert m.ndim == 3, m.shape
    T, S1, S2 = m.shape
    H, W = grid_hw
    assert S1 % H == 0 and S2 % W == 0, f'掩码 {S1}x{S2} 不能整除 token 网格 {H}x{W}'
    flat = sorted(i for g in time_groups for i in g)
    assert flat == list(range(T)), f'时间分组必须恰好覆盖 0..{T-1}'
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
    """一层输出 z 的三种池化（fp32）。

    z: (T',H',W',D) 或 (T',H'*W',D) 或 (T'*H'*W',D)，torch（任意 dtype/设备）或 numpy；
    w: mask_weights 的输出 (T',H',W')（或可 reshape 成 T'×S'）；
    delta_split: (early_latent_ids, late_latent_ids)，默认 delta_split_halves(T')；Wan 类传 delta_split_wan(T')；
    valid: 可选 (T',H',W') bool，global 只对 valid token 取均值（排除 padding，VDA 先例）。
    返回 {'target': (D,), 'global': (D,), 'delta': (D,)} numpy float32。断言 Σw>0、前后两半 Σw>0。
    """
    import torch
    w = torch.as_tensor(w).float()
    T = w.shape[0]
    zt = torch.as_tensor(z)
    w = w.to(zt.device)
    D = zt.shape[-1]
    zt = zt.float().reshape(T, -1, D)
    tw = w.reshape(T, -1)
    assert tw.shape[1] == zt.shape[1], f'token 数不符：z {tuple(zt.shape)} vs w {tuple(tw.shape)}'
    total = tw.sum()
    assert total > 0, 'Σw=0：目标掩码在 token 网格上为空'
    flat_z, flat_w = zt.reshape(-1, D), tw.reshape(-1)
    target = (flat_z * flat_w[:, None]).sum(0) / flat_w.sum()
    if valid is None:
        glob = flat_z.mean(0)
    else:
        v = torch.as_tensor(valid).to(zt.device).reshape(-1).bool()
        glob = flat_z[v].mean(0)
    early_ids, late_ids = delta_split if delta_split is not None else delta_split_halves(T)
    e_w, l_w = tw[early_ids], tw[late_ids]
    assert e_w.sum() > 0 and l_w.sum() > 0, 'delta：前半或后半 Σw=0'
    early = (zt[early_ids] * e_w[:, :, None]).sum((0, 1)) / e_w.sum()
    late = (zt[late_ids] * l_w[:, :, None]).sum((0, 1)) / l_w.sum()
    out = dict(target=target, glob=glob, delta=late - early)
    res = {k if k != 'glob' else 'global': v.detach().float().cpu().numpy() for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in res.values()), '池化结果含非有限数'
    return res


def pool_framewise(z, w2d, valid=None) -> dict[str, np.ndarray]:
    """逐帧模型（sd21_frame，计划 §2.6）备选口径：z (T,H',W',D)，w2d (T,H',W') 每帧空间覆盖率。
    target = 各帧 target 的时间平均；global = 所有 token 均值；delta = 后 T/2 帧 target 均值 − 前 T/2 帧。
    注：若把 T 帧当作 tubelet=1 的时空网格直接用 pool_tokens，则是基线的 Σw 加权口径；两者择一由提特征步骤记日志。"""
    import torch
    zt = torch.as_tensor(z).float()
    T, D = zt.shape[0], zt.shape[-1]
    zt = zt.reshape(T, -1, D)
    w = torch.as_tensor(w2d).float().to(zt.device).reshape(T, -1)
    assert (w.sum(1) > 0).all(), '某帧 Σw=0'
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
    """hook 辅助：对每层输出调用 pool_tokens，累积成 {'target': (L,D), ...}。

    用法：
        pooler = LayerPooler(w, delta_split=pool.delta_split_wan(9))
        h = [blk.register_forward_hook(pooler.hook(to_grid)) for blk in model.blocks]   # to_grid: output -> (T',H',W',D)
        ...forward...; for x in h: x.remove(); res = pooler.result()   # dict of (L,D) float32
    """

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
