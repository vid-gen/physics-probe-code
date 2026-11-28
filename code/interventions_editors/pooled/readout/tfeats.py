"""Unified loader for the Genesis layer features in T/features/genesis (two layouts, both fp16 on disk -> float64 here).

T = OUTPUT_ROOT/paper_runs_20261105 (run root).  The feature files were deleted after acceptance; this loader documents
their layout and is needed to rerun the readouts / edits from re-extracted features.
venc layout (V-JEPA 2.1-L, Qwen3-VL-8B vision; video-encoder extractor):
    T/features/genesis/<ckpt>/main/<episode_id>.npz   keys {mode}_{pool} (L,D), layer_names, sample_id, video_sha
C-store layout (DINOv3-L, VGGT, Cosmos, LTX; frame/diffusion extractor):
    T/features/genesis/<row>/<group>/<episode_id>.npz keys {mode}_{pool} (Lsigma,D), feature_axis, episode_id, video_sha
MODELS maps the short model name used in the results to (layout, directory, groups).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('OUTPUT_ROOT', 'outputs'))
T = ROOT / 'paper_runs_20261105'
FROOT = T / 'features/genesis'
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'genesis_data'))
from mass_probe.genesis import data as D

TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
SEEDS = [91801, 91802, 91803]
SIGMA = ['t0', 't150', 't255', 't420', 't671']

MODELS = {
    'vjepa21_vitl': ('venc', 'vjepa21_vitl', 'main', 'main'),
    'videomaev2_g': ('venc', 'videomaev2_g', 'main', 'main'),
    'qwen3vl_8b_vis': ('venc', 'qwen3vl_8b_vis', 'main', 'main'),
    'dinov3_vitl16': ('c', 'dinov3_vitl16_frame', 'e0', 'e12'),
    'vggt_1b': ('c', 'vggt_1b_frame', 'e0', 'e12'),
    'cosmos25_2b': ('c', 'cosmos25_2b', 'e0', 'e12'),
    'ltx25_22b': ('c', 'ltx25_22b', 'e0', 'e12'),
    'vjepa21_vitl_randinit': ('venc', 'vjepa21_vitl_randinit', 'main', 'main'),
    'dinov3_vitl16_randinit': ('c', 'dinov3_vitl16_frame_randinit', 'e0', 'e12'),
    'vggt_1b_randinit': ('c', 'vggt_1b_frame_randinit', 'e0', 'e12'),
    'lowlevel_pixels': ('c', 'lowlevel_pixels', 'e0', 'e12'),
    'lowlevel_framediff': ('c', 'lowlevel_framediff', 'e0', 'e12'),
    'lowlevel_flow': ('c', 'lowlevel_flow', 'e0', 'e12'),
}
OLD_RESULTS = {
    'vjepa21_vitl': None,
    'videomaev2_g': ROOT / 'first_round/genesis_readouts/videomaev2_g/main',
    'qwen3vl_8b_vis': None,
    'dinov3_vitl16': ROOT / 'first_round/genesis_probe/dinov3_vitl16_frame',
    'vggt_1b': ROOT / 'first_round/genesis_probe/vggt_1b_frame',
    'cosmos25_2b': ROOT / 'first_round/genesis_probe/cosmos25_2b',
    'ltx25_22b': ROOT / 'first_round/genesis_probe/ltx25_22b',
}


def feature_key(task, mode):
    pool = 'delta' if task == 'direction' else 'target'
    return 'ordered_global' if mode == 'global' else f'{mode}_{pool}'


import json as _json
import os as _os
DATASET = _os.environ.get('GENESIS_DATASET', 'main')
if DATASET == 'decorrelated':
    FROOT = T / 'features/genesis_decorrelated'
    _DEC = _json.loads((T / 'B/decorrelated/manifest_decorrelated.json').read_text()) if (T / 'B/decorrelated/manifest_decorrelated.json').exists() else []
    D.load_manifest = lambda task=None, verify_sha=True: _json.loads(_json.dumps([r for r in _DEC if task is None or r['task'] == task]))


def task_rows(task):
    return D.load_manifest(task)


def _path(model, row, mode):
    layout, d, g0, g12 = MODELS[model]
    g = g0 if mode.startswith('ordered') else g12
    if d == 'ltx25_22b' and mode in ('shuffle', 'reverse'):
        g = 'e34'
    if layout == 'venc' and DATASET != 'main':
        g = DATASET
    return FROOT / d / g / f"{row['episode_id']}.npz"


def axis_names(model, mode='ordered', task=None):
    rows = task_rows(task or 'mass')
    with np.load(_path(model, rows[0], mode), allow_pickle=False) as d:
        if MODELS[model][0] == 'venc':
            return [str(s) for s in d['layer_names']]
        return [str(s) for s in d['feature_axis']]


def load(model, task, key, rows=None, sigma=None, layers=None, dtype=np.float64):
    """(N, L', D) array in manifest order of `task` plus the axis names.
    sigma: keep only pseudo-layers of that sigma key ('t671'); layers: list of axis indices to keep (after sigma filter)."""
    rows = rows or task_rows(task)
    mode = key.rsplit('_', 1)[0]
    vals, axis = [], None
    for r in rows:
        with np.load(_path(model, r, mode), allow_pickle=False) as d:
            if MODELS[model][0] == 'venc':
                assert str(d['sample_id']) == r['episode_id']
                a = [str(s) for s in d['layer_names']]
            else:
                assert str(d['episode_id']) == r['episode_id']
                a = [str(s) for s in d['feature_axis']]
            if axis is None:
                axis = a
            assert a == axis
            vals.append(d[key])
    x = np.stack(vals).astype(dtype)
    assert np.isfinite(x).all()
    if sigma is not None:
        keep = [i for i, n in enumerate(axis) if n.split('/', 1)[0] == sigma]
        assert keep, (model, sigma)
        x, axis = x[:, keep], [axis[i] for i in keep]
    if layers is not None:
        x, axis = x[:, layers], [axis[i] for i in layers]
    return x, axis


def complete(model, modes=('ordered',)):
    """Number of episodes whose feature file exists for all given modes."""
    rows = D.load_manifest()
    n = 0
    for r in rows:
        ok = True
        for m in modes:
            p = _path(model, r, m)
            if not p.exists():
                ok = False
                break
        n += ok
    return n, len(rows)
