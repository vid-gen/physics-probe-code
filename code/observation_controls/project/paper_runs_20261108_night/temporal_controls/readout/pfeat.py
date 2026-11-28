"""an earlier pipeline stage (paper_runs_20261108_night): loader for the Genesis main-set features of this round (T4/features/genesis_main).

  rows(task, win)            -> locked-manifest rows of `task` (manifest order) with labels of the window:
                                win 'w32': label fields replaced by labels_genesis_w32.csv (c=32, observation end = frame 31);
                                win 'w33' / 'old': manifest labels unchanged (= c=33; w33 csv is identical for these tasks).
                                row['prefix_frames'] is set to the window prefix (w32 -> 32, others 33; gravity 17).
  load(model, win, mode, rows, positions=None) -> (x (N, L, D) float64, axis names)
       mode in ordered/static/terminal/shuffle; key = <mode>_target (target-mask pooling, the main key of all readouts)
       model kinds:
         frame (dinov3_vitl16, vggt_1b): perframe/<model>_frame/<id>.npz target (33,L,D) fp32 -> mean over the frame indices of
               the window and condition (mass_probe.genesis.data.source_indices(c, mode, 32); w32 c=32, old c=manifest prefix).
               shuffle == ordered for these models (same multiset of frames, time average).
         venc  (vjepa21_vitl, qwen3vl_8b_vis): w32/venc_e0 (ordered), w32/venc_e12 (static/terminal/shuffle), old/venc (all modes)
         store (ltx25_22b, cosmos25_2b): w33/store/<model>/<e0|e12>/<id>.npz, axis restricted to sigma* of the task.
               For LTX/Cosmos 'old' == 'w33' (same 33 frames).
  WINDOW[model] = window used this round; CAND[model] = previous rounds' candidate positions (None = all layers).
"""
from __future__ import annotations

import os
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T4 = ROOT / 'paper_runs_20261108_night'
FE = T4 / 'features/genesis_main'
LAB = T4 / 'results/genesis_temporal/labels'
sys.path.insert(0, str(ROOT / 'dinov3/core/src'))
from mass_probe.genesis import data as D

KIND = {'dinov3_vitl16': 'frame', 'vggt_1b': 'frame', 'vjepa21_vitl': 'venc', 'qwen3vl_8b_vis': 'venc',
        'ltx25_22b': 'store', 'cosmos25_2b': 'store'}
WINDOW = {'dinov3_vitl16': 'w32', 'vggt_1b': 'w32', 'vjepa21_vitl': 'w32', 'qwen3vl_8b_vis': 'w32',
          'ltx25_22b': 'w33', 'cosmos25_2b': 'w33'}
NBLOCKS = {'dinov3_vitl16': 24, 'vggt_1b': 24, 'vjepa21_vitl': 24, 'qwen3vl_8b_vis': 27, 'ltx25_22b': 48, 'cosmos25_2b': 28}
CAND = {'dinov3_vitl16': ['L06', 'L12', 'L18', 'L24'], 'vggt_1b': ['enc', 'L6', 'L12', 'L18', 'L24']}
NAME = {'dinov3_vitl16': 'DINOv3-L', 'vjepa21_vitl': 'V-JEPA2.1-L', 'qwen3vl_8b_vis': 'Qwen3-VL-8B 视觉塔',
        'ltx25_22b': 'LTX-2.5', 'vggt_1b': 'VGGT-1B', 'cosmos25_2b': 'Cosmos-Predict2.5-2B 后训练版'}
MODES = ('ordered', 'static', 'terminal', 'shuffle')
SIGSTAR = json.loads((ROOT / 'paper_runs_20261105/base_pipeline/extract_c/selected_sigma_orig.json').read_text())


@lru_cache(maxsize=None)
def _labels(win):
    out = {}
    with (LAB / f'labels_genesis_{win}.csv').open() as f:
        for r in csv.DictReader(f):
            out[r['episode_id']] = r
    return out


SKIP = {'episode_id', 'task', 'group', 'trajectory_id', 'split_91801', 'split_91802', 'split_91803', 'window_frames',
        'observation_end_frame', 'manifest_prefix_frames'}


def prefix(row, win):
    if row['task'] == 'gravity' or win == 'old':
        return int(row['prefix_frames'])
    return 32 if win == 'w32' else 33


def rows(task, win):
    rs = D.load_manifest(task)
    lab = _labels('w32') if win == 'w32' else None
    for r in rs:
        r['manifest_prefix_frames'] = int(r['prefix_frames'])
        r['prefix_frames'] = prefix(r, win)
        if lab is not None:
            L = lab[r['episode_id']]
            assert int(L['window_frames']) == r['prefix_frames']
            for k, v in L.items():
                if k not in SKIP:
                    r[k] = float(v)
            assert all(L[f'split_{s}'] == r['splits'][str(s)] for s in (91801, 91802, 91803))
    return rs


def _path(model, win, mode, row):
    kind = KIND[model]
    if kind == 'frame':
        return FE / 'perframe' / f'{model}_frame' / f"{row['episode_id']}.npz"
    if kind == 'venc':
        if win == 'old':
            return FE / 'old/venc' / model / 'main' / f"{row['episode_id']}.npz"
        return FE / win / ('venc_e0' if mode == 'ordered' else 'venc_e12') / model / 'main' / f"{row['episode_id']}.npz"
    return FE / 'w33/store' / model / ('e0' if mode == 'ordered' else 'e12') / f"{row['episode_id']}.npz"


def load(model, win, mode, rs, positions=None, dtype=np.float64):
    assert mode in MODES, mode
    kind = KIND[model]
    if kind == 'store':
        assert win in ('w33', 'old'), (model, win)
    vals, axis = [], None
    for r in rs:
        with np.load(_path(model, win, mode, r), allow_pickle=False) as d:
            if kind == 'frame':
                assert str(d['episode_id']) == r['episode_id']
                a = [str(s) for s in d['axis']]
                c = prefix(r, win)
                idx = D.source_indices(c, mode, 32)
                assert idx.max() < d['target'].shape[0]
                v = d['target'][idx].astype(np.float64).mean(0)
            elif kind == 'venc':
                assert str(d['sample_id']) == r['episode_id']
                assert int(d['prefix_frames']) == prefix(r, win), (r['episode_id'], int(d['prefix_frames']))
                a = [str(s) for s in d['layer_names']]
                v = d[f'{mode}_target']
            else:
                assert str(d['episode_id']) == r['episode_id']
                a = [str(s) for s in d['feature_axis']]
                v = d[f'{mode}_target']
        if axis is None:
            axis = a
        assert a == axis
        vals.append(np.asarray(v, dtype=dtype))
    x = np.stack(vals)
    assert np.isfinite(x).all()
    if kind == 'store':
        sig = {SIGSTAR[model][r['task']] for r in rs}
        assert len(sig) == 1
        sig = sig.pop()
        keep = [i for i, n in enumerate(axis) if n.split('/', 1)[0] == sig]
        x, axis = x[:, keep], [axis[i] for i in keep]
    if positions is not None:
        keep = [axis.index(p) if p in axis else [n.split('/', 1)[-1] for n in axis].index(p) for p in positions]
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def count(model, win, mode, task=None):
    rs = rows(task, win) if task else [r for t in D.TASKS for r in rows(t, win)]
    return sum(_path(model, win, mode, r).exists() for r in rs), len(rs)
