"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + ''))
PKG = ROOT / 'main'
CODE = PKG / 'code_and_protocol'
MANIFEST = PKG / 'indices_and_checks' / 'locked_manifest.json'
MANIFEST_SHA = 'f43e6c45c50457dbcbab00f7dee6657f6101c67491cad9d7865dafa52b7f84f8'
TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'kinematics', 'acceleration', 'direction']
SEEDS = [91801, 91802, 91803]
MODES = ['ordered', 'static', 'terminal', 'shuffle', 'reverse']
FRAMES, SIZE = 32, 384
BLOCK_PERM = np.random.default_rng(92321).permutation(16)
assert BLOCK_PERM.tolist() == [0, 13, 11, 9, 10, 7, 6, 3, 14, 1, 12, 2, 8, 5, 4, 15], BLOCK_PERM

_MANIFEST_CACHE: dict = {}


def file_sha(path) -> str:
    """(Original non-English docstring omitted in the public release.)"""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load_manifest(task: str | None = None, verify_sha: bool = True) -> list[dict]:
    """(Original non-English docstring omitted in the public release.)"""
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
    """(Original non-English docstring omitted in the public release.)"""
    order = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
    rows = load_manifest()
    return [next(r for r in rows if r['task'] == t and r['splits']['91801'] == 'train') for t in order]


def episode_dir(row: dict) -> Path:
    """(Original non-English docstring omitted in the public release.)"""
    return PKG / 'data' / row['task'] / row['episode_id']


def load_visible(row: dict, verify: bool = True, future: str | None = None):
    """(Original non-English docstring omitted in the public release.)"""
    path = episode_dir(row) / 'video.npz'
    h = file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as d:
        assert c < len(d['rgb']), 'extract.py:93: the original view must have a future suffix'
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
    """(Original non-English docstring omitted in the public release.)"""
    return np.rint(np.linspace(0, prefix - 1, n)).astype('int64')


def source_indices(prefix: int, mode: str, n: int = FRAMES) -> np.ndarray:
    """(Original non-English docstring omitted in the public release.)"""
    original = sample_indices(prefix, n)
    if mode == 'ordered':
        return original
    if mode == 'static':
        return np.zeros(n, dtype='int64')
    if mode == 'terminal':
        return np.full(n, prefix - 1, dtype='int64')
    if mode == 'shuffle':
        assert n == 32, 'BLOCK_PERM is only defined for 32 frames (16 two-frame blocks)'
        return original.reshape(16, 2)[BLOCK_PERM].reshape(32)
    if mode == 'reverse':
        return original[::-1].copy()
    raise ValueError(mode)


def native_indices(prefix: int, mode: str) -> np.ndarray:
    """(Original non-English docstring omitted in the public release.)"""
    assert (prefix - 1) % 4 == 0, f'native mode requires a 4k+1 frame prefix, got {prefix}'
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
    """(Original non-English docstring omitted in the public release.)"""
    s = source_indices(prefix, mode, 32)
    return np.concatenate([s[:1], s])


def frame_indices(prefix: int, mode: str, layout: str = 'sampled', n: int = FRAMES) -> np.ndarray:
    """(Original non-English docstring omitted in the public release.)"""
    if layout == 'sampled':
        return source_indices(prefix, mode, n)
    if layout == 'native':
        return native_indices(prefix, mode)
    if layout == 'padfirst':
        return padfirst_indices(prefix, mode)
    raise ValueError(layout)



def prepare(rgb: np.ndarray, mask: np.ndarray, idx, size: int = SIZE):
    """(Original non-English docstring omitted in the public release.)"""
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
    """(Original non-English docstring omitted in the public release.)"""
    rgb, mask, h = load_visible(row, future=future)
    idx = frame_indices(len(rgb), mode, layout, n)
    x, m = prepare(rgb, mask, idx, size)
    return x, m, idx, h
