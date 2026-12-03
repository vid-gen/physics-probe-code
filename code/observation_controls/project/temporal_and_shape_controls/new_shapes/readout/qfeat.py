"""an earlier pipeline stage: loader of Q's features (mirror of temporal_controls/readout/pfeat.py; same keys, same window rule, same pooling).

  shape_rows(task, shape, win) -> new-shape rows (manifest order) of one scene x shape, labels of the window
        (Q/labels/make_labels_shape.py: w32 c=32 for the 32-frame models, w33 c=33 for LTX/Cosmos; 'old' = w33 labels with the
        previous rounds' sampled 32-frame input for the frame/venc models = rint(linspace(0,32,32))).
  spins_rows() -> the 998 ABO turntable objects (subset manifest order).
  load(model, ds, win, mode, rows, positions=None) -> (x (N, L, D) float64, axis)
     ds 'shape' | 'spins'; mode ordered/static/terminal/shuffle; key <mode>_target.
     frame models: features/Q_<ds>/perframe/<model>_frame/<id>.npz (33 frames) -> mean over data.source_indices(c, mode, 32)
     venc models : features/Q_<ds>/<win>/venc_<e0|e12>/<model>/q<ds>[old]/<id>.npz
     store models: features/Q_<ds>/w33/store/<model>/<e0|e12>/<id>.npz, axis restricted to sigma (shape: selected_sigma of the
                   task = t671; spins: t420)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T4 = ROOT / 'temporal_and_shape_controls'
FE = T4 / 'features'
LAB = T4 / 'results/genesis_new_shapes/labels'
sys.path.insert(0, str(ROOT / 'dinov3/core/src'))
from mass_probe.genesis import data as D

sys.path.insert(0, str(T4 / 'temporal_controls/readout'))
from pfeat import KIND, WINDOW, NBLOCKS, NAME, MODES, SIGSTAR

PKG_NEW = ROOT / 'genesis_new_shapes_pack'
SUB_MASS = PKG_NEW / '05_mass_batch_supplement'
SPINS_MANIFEST = T4 / 'new_shapes/spins/spins_subset_manifest.json'
SPINS_SIGMA = 't420'


@lru_cache(maxsize=None)
def _manifest():
    a = json.loads((PKG_NEW / '02_labels_and_splits' / 'manifest_shape.json').read_text())
    b = json.loads((SUB_MASS / '02_labels_and_splits' / 'manifest_mass_shape.json').read_text())
    return a + b


@lru_cache(maxsize=None)
def _labels(c):
    with (LAB / f'labels_shape_w{c}.csv').open() as f:
        return {r['episode_id']: r for r in csv.DictReader(f)}


LABEL_KEYS = ['mass_log10', 'friction', 'mu', 'speed_mean', 'vx', 'vy', 'vz', 'terminal_speed', 'position_x', 'position_y', 'end_x',
              'end_y', 'future_displacement', 'observation_seconds']


def prefix(win):
    return {'w32': 32, 'w33': 33, 'old': 33}[win]


def shape_rows(task, shape, win):
    lab = _labels(32 if win == 'w32' else 33)
    out = []
    for r0 in _manifest():
        if r0['task'] != task or r0['shape'] != shape:
            continue
        r = dict(r0)
        L = lab[r['episode_id']]
        assert int(L['window_frames']) == prefix(win) or win == 'old'
        for k in LABEL_KEYS:
            r[k] = float(L[k])
        r['manifest_prefix_frames'] = int(r0['prefix_frames'])
        r['prefix_frames'] = prefix(win)
        assert all(L[f'split_{s}'] == r['splits'][str(s)] for s in (91801, 91802, 91803))
        out.append(r)
    return out


@lru_cache(maxsize=None)
def _spins():
    return json.loads(SPINS_MANIFEST.read_text())


def spins_rows():
    return [dict(r) for r in _spins()['rows']]


def _path(model, ds, win, mode, row):
    kind = KIND[model]
    if kind == 'frame':
        return FE / f'Q_{ds}' / 'perframe' / f'{model}_frame' / f"{row['episode_id']}.npz"
    if kind == 'venc':
        sub = f'q{ds}old' if win == 'old' else f'q{ds}'
        w = 'old' if win == 'old' else win
        return FE / f'Q_{ds}' / w / ('venc_e0' if mode == 'ordered' else 'venc_e12') / model / sub / f"{row['episode_id']}.npz"
    return FE / f'Q_{ds}' / 'w33/store' / model / ('e0' if mode == 'ordered' else 'e12') / f"{row['episode_id']}.npz"


def frame_indices(win, mode):
    if win == 'old':
        assert mode == 'ordered'
        return D.sample_indices(33)
    return D.source_indices(prefix(win), mode, 32)


def load(model, ds, win, mode, rs, positions=None, dtype=np.float64):
    assert mode in MODES, mode
    kind = KIND[model]
    if kind == 'store':
        assert win in ('w33', 'old'), (model, win)
    vals, axis = [], None
    for r in rs:
        with np.load(_path(model, ds, win, mode, r), allow_pickle=False) as d:
            if kind == 'frame':
                assert str(d['episode_id']) == r['episode_id']
                a = [str(s) for s in d['axis']]
                idx = frame_indices(win, mode)
                assert idx.max() < d['target'].shape[0]
                v = d['target'][idx].astype(np.float64).mean(0)
            elif kind == 'venc':
                assert str(d['sample_id']) == r['episode_id']
                assert int(d['prefix_frames']) == (33 if win == 'old' else prefix(win)), (r['episode_id'], int(d['prefix_frames']))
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
        sig = {SPINS_SIGMA if ds == 'spins' else SIGSTAR[model][r['task']] for r in rs}
        assert len(sig) == 1
        sig = sig.pop()
        keep = [i for i, n in enumerate(axis) if n.split('/', 1)[0] == sig]
        x, axis = x[:, keep], [axis[i] for i in keep]
    if positions is not None:
        keep = [axis.index(p) if p in axis else [n.split('/', 1)[-1] for n in axis].index(p) for p in positions]
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def count(model, ds, win, mode, rs):
    return sum(_path(model, ds, win, mode, r).exists() for r in rs), len(rs)
