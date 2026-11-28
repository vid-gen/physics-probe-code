"""Genesis data reading and input sampling (model-independent). The Genesis package is read-only.

Source conventions (genesis_protocol / original Genesis package code; line numbers refer to the original files):
- manifest = the locked Genesis main-set manifest (SHA f43e6c45...), original order; labels are top-level fields.
- visible prefix rgb[:prefix_frames]: genesis_core/extract.py:83-94 load_visible (original view asserts prefix < len(rgb), :93).
- sampling ix=np.rint(np.linspace(0,len-1,32)).astype(int64): extract.py:38.
- resizing bilinear+antialias / mask area: extract.py:39-42.
- static/terminal feed a single frame rgb[j:j+1]; internal linspace(0,0,32) is all zeros -> repeated 32 times: extract.py:138-141.
- shuffle/reverse: temporal_capacity/b_common.py:13 BLOCK_PERM=default_rng(92321).permutation(16); :18-24 indices().
- video_sha = SHA256 of the bytes of video.npz: physics_clearcontrast/feature_integrity.py:7-30.
4k+1-frame models (Wan/WoW/Cosmos): native_indices() gives the native 33/17 frames; padfirst_indices() gives "32 sampled
frames preceded by the first frame" (33 frames).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', 'data'))
PKG = ROOT / 'genesis_main'
CODE = Path(__file__).resolve().parents[3] / 'genesis_protocol'
MANIFEST = Path(os.environ.get('GENESIS_MANIFEST', str(PKG / 'manifest_locked.json')))
MANIFEST_SHA = 'f43e6c45c50457dbcbab00f7dee6657f6101c67491cad9d7865dafa52b7f84f8'
TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'kinematics', 'acceleration', 'direction']
SEEDS = [91801, 91802, 91803]
MODES = ['ordered', 'static', 'terminal', 'shuffle', 'reverse']
FRAMES, SIZE = 32, 384
BLOCK_PERM = np.random.default_rng(92321).permutation(16)
assert BLOCK_PERM.tolist() == [0, 13, 11, 9, 10, 7, 6, 3, 14, 1, 12, 2, 8, 5, 4, 15], BLOCK_PERM

_MANIFEST_CACHE: dict = {}


def file_sha(path) -> str:
    """Streaming SHA256 (same algorithm as feature_integrity.py:7-13)."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load_manifest(task: str | None = None, verify_sha: bool = True) -> list[dict]:
    """Rows of the locked manifest (deep copy) in the original order; with task, only that task's rows (the order readouts.run_feature expects)."""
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
    """Smoke test: the first split-91801 training row of every task (same rule as extract.py:114, readouts.TARGETS order)."""
    order = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
    rows = load_manifest()
    return [next(r for r in rows if r['task'] == t and r['splits']['91801'] == 'train') for t in order]


def episode_dir(row: dict) -> Path:
    """Episode directory inside the local data package (the episode_dir in the manifest is an absolute path of the original machine and is not used)."""
    return PKG / 'episodes' / row['task'] / row['episode_id']


def load_visible(row: dict, verify: bool = True, future: str | None = None):
    """Return (rgb[:c] uint8 (c,384,384,3), mask[:c] uint8 (c,384,384), video_sha).

    future=None is the normal case; future in {'random','invert'} is the future-isolation check: pixels after c are
    replaced by random / inverted values and the mask is zeroed, then the same truncation is applied (as in
    run_temporal.py:28-30).  The truncated arrays must equal the normal input element-wise; the caller then encodes them
    and verifies that the features are identical.
    """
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
    """ix=np.rint(np.linspace(0,prefix-1,n)) (extract.py:38; np.rint rounds half to even)."""
    return np.rint(np.linspace(0, prefix - 1, n)).astype('int64')


def source_indices(prefix: int, mode: str, n: int = FRAMES) -> np.ndarray:
    """Source-frame indices of the n baseline frames (relative to the visible prefix).

    ordered/shuffle/reverse are identical to b_common.indices (shuffle is defined only for n=32);
    static=[0]*n, terminal=[prefix-1]*n (extract.py:138-141: a single frame is fed, linspace(0,0,n) is all zeros).
    Consistent with source_indices_by_condition of the released sample manifest (self-checked).
    """
    original = sample_indices(prefix, n)
    if mode == 'ordered':
        return original
    if mode == 'static':
        return np.zeros(n, dtype='int64')
    if mode == 'terminal':
        return np.full(n, prefix - 1, dtype='int64')
    if mode == 'shuffle':
        assert n == 32, 'BLOCK_PERM is defined only for 32 frames (16 two-frame blocks)'
        return original.reshape(16, 2)[BLOCK_PERM].reshape(32)
    if mode == 'reverse':
        return original[::-1].copy()
    raise ValueError(mode)


def native_indices(prefix: int, mode: str) -> np.ndarray:
    """Frame indices of the "native prefix" for 4k+1-frame models (length = prefix, i.e. 33 or 17).

    Rule (single definition): define the mode sequence on the 32 sampled frames, s=source_indices(prefix,mode,32), then
    map it back to the native frame slots j=0..prefix-1: if j occurs among the 32 samples, take its first sample position
    p(j) and set native[j]=s[p(j)]; if j is not sampled (frame 16 of a 33-frame prefix), native[j]=j stays in place.
      - 33 frames: native = s[:16] + [16] + s[16:] (33-frame subsequence reordered, frame 16 kept in place); reverse is
        the full reversal 32..0.
      - 17 frames (gravity): ix32=[0,1,1,2,...,15,15,16], p(0)=0, p(j)=2j-1 -> the second frame of each two-frame block,
        still a permutation of 0..16; reverse is 16..0.  (The 17-frame case follows the same rule; only the 33-frame
        case was specified explicitly.)
      - ordered -> 0..prefix-1; static -> [0]*prefix; terminal -> [prefix-1]*prefix.
    """
    assert (prefix - 1) % 4 == 0, f'native mode requires a 4k+1-frame prefix, got {prefix}'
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
    """Alternative layout: "32 sampled frames preceded by the first frame" (33 frames): [s[0]] + s, s=source_indices(prefix,mode,32)."""
    s = source_indices(prefix, mode, 32)
    return np.concatenate([s[:1], s])


def frame_indices(prefix: int, mode: str, layout: str = 'sampled', n: int = FRAMES) -> np.ndarray:
    """Single entry point. layout: 'sampled' (baseline n frames, default 32; the 17-frame 256-px rows use n=17, ordered only),
    'native' (4k+1 native 33/17 frames), 'padfirst' (first frame + 32 sampled frames = 33 frames)."""
    if layout == 'sampled':
        return source_indices(prefix, mode, n)
    if layout == 'native':
        return native_indices(prefix, mode)
    if layout == 'padfirst':
        return padfirst_indices(prefix, mode)
    raise ValueError(layout)



def prepare(rgb: np.ndarray, mask: np.ndarray, idx, size: int = SIZE):
    """Select frames by index and resize (extract.py:39-42, computed on CPU with the same operators as the original).

    Returns x: torch.float32 (T,3,size,size) in [0,1] (no model normalisation); m: torch.float32 (T,size,size) mask
    coverage.  size=384 is the identity (native 384).  Model-specific normalisation/layout is done by each extractor;
    the mask is used only for pooling and is never fed to the model.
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
    """Convenience: load_visible + frame_indices + prepare. Returns (x, m, idx, video_sha)."""
    rgb, mask, h = load_visible(row, future=future)
    idx = frame_indices(len(rgb), mode, layout, n)
    x, m = prepare(rgb, mask, idx, size)
    return x, m, idx, h
