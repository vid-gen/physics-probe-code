"""Genesis 数据读取与输入采样（模型无关）。PKG 只读。

源码约定（PKG/03_code_and_protocol 下，行号为原文件）：
- 清单 = 04_index_and_audit/locked_manifest.json（SHA f43e6c45…，即原 manifest），按原顺序；标签取顶层字段（I1 §2）。
- 截取可见前缀 rgb[:prefix_frames]：motion_encoders_32x384/genesis_core/extract.py:83-94 load_visible
  （原 view 断言 prefix < len(rgb)，:93）。
- 采样 ix=np.rint(np.linspace(0,len-1,32)).astype(int64)：extract.py:38。
- 缩放 bilinear+antialias / 掩码 area：extract.py:39-42。
- static/terminal 送单帧 rgb[j:j+1]，内部 linspace(0,0,32) 全 0 -> 重复 32 次：extract.py:138-141。
- shuffle/reverse：temporal_capacity/b_common.py:13 BLOCK_PERM=default_rng(92321).permutation(16)；:18-24 indices()。
- video_sha = 视频文件 video.npz 字节的 SHA256：high_contrast_motion/feature_integrity.py:7-30。
4k+1 模型（Wan/WoW/Cosmos）：native_indices() 给原生 33/17 帧；padfirst_indices() 给 "32 采样帧前补首帧" 33 帧。
"""
from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
PKG = ROOT / 'genesis_controlled_pack'
CODE = PKG / '03_code_and_protocol'
MANIFEST = PKG / '04_index_and_audit' / 'locked_manifest.json'
MANIFEST_SHA = 'f43e6c45c50457dbcbab00f7dee6657f6101c67491cad9d7865dafa52b7f84f8'
TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'kinematics', 'acceleration', 'direction']
SEEDS = [91801, 91802, 91803]
MODES = ['ordered', 'static', 'terminal', 'shuffle', 'reverse']
FRAMES, SIZE = 32, 384
BLOCK_PERM = np.random.default_rng(92321).permutation(16)
assert BLOCK_PERM.tolist() == [0, 13, 11, 9, 10, 7, 6, 3, 14, 1, 12, 2, 8, 5, 4, 15], BLOCK_PERM

_MANIFEST_CACHE: dict = {}


def file_sha(path) -> str:
    """流式 SHA256（feature_integrity.py:7-13 同算法）。"""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load_manifest(task: str | None = None, verify_sha: bool = True) -> list[dict]:
    """原始锁定清单的行（深拷贝），保持原顺序；task 给定时只返回该任务的行（readouts.run_feature 要求的顺序）。"""
    if 'rows' not in _MANIFEST_CACHE:
        rows = json.loads(MANIFEST.read_text(encoding='utf-8'))
        assert len(rows) == 1332 and len({r['episode_id'] for r in rows}) == 1332
        _MANIFEST_CACHE['rows'] = rows
    rows = _MANIFEST_CACHE['rows']
    if task is not None:
        assert task in TASKS, task
        rows = [r for r in rows if r['task'] == task]
    return json.loads(json.dumps(rows))


def smoke_rows() -> list[dict]:
    """S0 用：每任务第一条 91801 训练样本（extract.py:114 同规则，按 readouts.TARGETS 顺序 = 下列顺序）。"""
    order = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
    rows = load_manifest()
    return [next(r for r in rows if r['task'] == t and r['splits']['91801'] == 'train') for t in order]


def episode_dir(row: dict) -> Path:
    """本机包内路径（清单里的 episode_dir 是原机器绝对路径，不可用；I1 §7）。"""
    return PKG / '01_data' / row['task'] / row['episode_id']


def load_visible(row: dict, verify: bool = True, future: str | None = None):
    """返回 (rgb[:c] uint8 (c,384,384,3), mask[:c] uint8 (c,384,384), video_sha)。

    future=None 正常；future in {'random','invert'} 为未来隔离检查：先把 c 之后的像素改为随机 / 反相、
    掩码清零，再同样截断（run_temporal.py:28-30 做法）。截断后数组必须与正常输入逐元素相等，
    下游代码再把它送入完整 encode，验证特征逐元素相等。
    """
    path = episode_dir(row) / 'video.npz'
    h = file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as d:
        assert c < len(d['rgb']), 'extract.py:93：原 view 必须有未来后缀'
        if future is None:
            return d['rgb'][:c].copy(), d['target_mask'][:c].copy(), h
        rgb, mask = d['rgb'].copy(), d['target_mask'].copy()
    if future == 'random':
        rng = np.random.default_rng(1001)
        rgb[c:] = rng.integers(0, 256, rgb[c:].shape, dtype='uint8')
    elif future == 'invert':
        rgb[c:] = 255 - rgb[c:]
    else:
        raise ValueError(future)
    mask[c:] = 0
    return rgb[:c].copy(), mask[:c].copy(), h



def sample_indices(prefix: int, n: int = FRAMES) -> np.ndarray:
    """ix=np.rint(np.linspace(0,prefix-1,n))（extract.py:38；np.rint 四舍六入五取偶）。"""
    return np.rint(np.linspace(0, prefix - 1, n)).astype('int64')


def source_indices(prefix: int, mode: str, n: int = FRAMES) -> np.ndarray:
    """基线口径的 n 帧源帧索引（相对可见前缀）。

    ordered/shuffle/reverse 与 b_common.indices 完全一致（shuffle 仅 n=32 有定义）；
    static=[0]*n、terminal=[prefix-1]*n（extract.py:138-141：单帧送入后 linspace(0,0,n) 全 0）。
    与 sample_manifest.json 的 source_indices_by_condition 一致（自测已核）。
    """
    original = sample_indices(prefix, n)
    if mode == 'ordered':
        return original
    if mode == 'static':
        return np.zeros(n, dtype='int64')
    if mode == 'terminal':
        return np.full(n, prefix - 1, dtype='int64')
    if mode == 'shuffle':
        assert n == 32, 'BLOCK_PERM 只对 32 帧（16 个两帧块）定义'
        return original.reshape(16, 2)[BLOCK_PERM].reshape(32)
    if mode == 'reverse':
        return original[::-1].copy()
    raise ValueError(mode)


def native_indices(prefix: int, mode: str) -> np.ndarray:
    """4k+1 模型的 "原生前缀" 帧索引（长度 = prefix，即 33 或 17），计划 §2.1 / §3 E2 注。

    规则（统一定义）：先在 32 采样帧上定义模式序列 s=source_indices(prefix,mode,32)，
    再映射回原生帧槽 j=0..prefix-1：若 j 在 32 采样中出现过，取它首次出现的采样位置 p(j)，native[j]=s[p(j)]；
    若 j 未被采样（33 帧前缀的第 16 帧），native[j]=j 原位不动。
      - 33 帧：native = s[:16] + [16] + s[16:]（"33 帧子序列重排、第 16 帧留原位"）；reverse 即 32..0 完整倒序。
      - 17 帧（gravity）：ix32=[0,1,1,2,...,15,15,16]，p(0)=0, p(j)=2j-1 -> 取每个两帧块的第二帧，结果仍是 0..16 的排列；
        reverse 即 16..0。[DEVIATION 待 G1 确认：计划只写了 33 帧情形，17 帧按此统一规则]
      - ordered -> 0..prefix-1；static -> [0]*prefix；terminal -> [prefix-1]*prefix。
    """
    assert (prefix - 1) % 4 == 0, f'native 模式要求 4k+1 帧前缀，得到 {prefix}'
    if mode == 'static':
        return np.zeros(prefix, dtype='int64')
    if mode == 'terminal':
        return np.full(prefix, prefix - 1, dtype='int64')
    ix = sample_indices(prefix, 32)
    s = source_indices(prefix, mode, 32)
    out = np.arange(prefix, dtype='int64')
    for j in range(prefix):
        hit = np.flatnonzero(ix == j)
        if len(hit):
            out[j] = s[hit[0]]
    assert np.array_equal(np.sort(out), np.arange(prefix)), (mode, out)
    return out


def padfirst_indices(prefix: int, mode: str) -> np.ndarray:
    """U2 备选："32 采样帧前补一次首帧凑 33"：[s[0]] + s，s=source_indices(prefix,mode,32)。"""
    s = source_indices(prefix, mode, 32)
    return np.concatenate([s[:1], s])


def frame_indices(prefix: int, mode: str, layout: str = 'sampled', n: int = FRAMES) -> np.ndarray:
    """统一入口。layout: 'sampled'（基线 n 帧，默认 32；U10 的 256_17f 行用 n=17 且仅 ordered）、
    'native'（4k+1 原生 33/17 帧）、'padfirst'（32 帧前补首帧 = 33 帧）。"""
    if layout == 'sampled':
        return source_indices(prefix, mode, n)
    if layout == 'native':
        return native_indices(prefix, mode)
    if layout == 'padfirst':
        return padfirst_indices(prefix, mode)
    raise ValueError(layout)



def prepare(rgb: np.ndarray, mask: np.ndarray, idx, size: int = SIZE):
    """按索引取帧并缩放（extract.py:39-42，CPU 上计算，与原实现同算子）。

    返回 x: torch.float32 (T,3,size,size) 取值 [0,1]（未做模型归一化）；m: torch.float32 (T,size,size) 掩码覆盖率。
    size=384 时为恒等（原生 384）。模型归一化/布局由各下游代码自己做；掩码只用于池化，不得送入模型。
    """
    import torch
    import torch.nn.functional as F
    idx = np.asarray(idx, dtype='int64')
    x = torch.from_numpy(np.ascontiguousarray(rgb[idx])).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
    m = torch.from_numpy(np.ascontiguousarray(mask[idx])).float()[:, None]
    m = F.interpolate(m, size=(size, size), mode='area')
    return x, m[:, 0]


def load_prepared(row: dict, mode: str = 'ordered', layout: str = 'sampled', n: int = FRAMES,
                  size: int = SIZE, future: str | None = None):
    """便捷：load_visible + frame_indices + prepare。返回 (x, m, idx, video_sha)。"""
    rgb, mask, h = load_visible(row, future=future)
    idx = frame_indices(len(rgb), mode, layout, n)
    x, m = prepare(rgb, mask, idx, size)
    return x, m, idx, h
