"""Nine-condition material feature reader, plus original friction regression anchor.

rows(task='material', win='w32', cond='normal') -> normalized manifest rows.
load(model, win, cond, rows, positions=None, dtype=np.float64) -> (N,L,D), axis.
Features are rooted exclusively at T6/features/genesis_mat.
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

T6 = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(T6 / 'material_readout/extract'))
import mstore as MS
sys.path.insert(0, str(MS.ROOT / 'temporal_and_shape_controls/temporal_controls/readout'))
import pfeat as PF

ROOT, T4, D = MS.ROOT, PF.T4, MS.D
FE = T6 / 'features/genesis_mat'
KIND, WINDOW, NBLOCKS, NAME, CAND = PF.KIND, PF.WINDOW, PF.NBLOCKS, PF.NAME, PF.CAND
SIGSTAR = {m: dict(v, material='t671') for m, v in PF.SIGSTAR.items()}
COND = {
    'normal': ('orig', 'ordered'), 'static': ('orig', 'static'),
    'terminal': ('orig', 'terminal'), 'shuffle': ('orig', 'shuffle'),
    'reverse': ('orig', 'reverse'), 'yaw35': ('yaw35', 'ordered'),
    'elev15': ('elev15', 'ordered'), 'box': ('box', 'ordered'),
    'cylinder': ('cylinder', 'ordered'),
    'anchor_normal': ('anchor_friction', 'ordered'),
    'anchor_friction': ('anchor_friction', 'ordered'), 'ordered': ('orig', 'ordered'),
}
MODES = tuple(c for c in COND if c not in ('anchor_normal', 'anchor_friction', 'ordered'))


@lru_cache(maxsize=None)
def _anchor_labels(win):
    if win != 'w32':
        return None
    path = T4 / 'results/genesis_temporal/labels/labels_genesis_w32.csv'
    with path.open() as fh:
        return {r['episode_id']: r for r in csv.DictReader(fh)}


def rows(task='material', win='w32', cond='normal'):
    assert win in ('w32', 'w33'), win
    set_name, _ = COND[cond]
    if task == 'friction' or set_name == 'anchor_friction':
        rs = MS.anchor_rows(win)
        labels = _anchor_labels(win)
        if labels is not None:
            for r in rs:
                lab = labels[r['episode_id']]
                assert all(lab[f'split_{s}'] == r['splits'][str(s)] for s in D.SEEDS)
                for k, v in lab.items():
                    if k not in PF.SKIP:
                        r[k] = float(v)
        return rs
    assert task == 'material', task
    return MS.material_rows(set_name, win)


def prefix(row, win):
    return 32 if win == 'w32' else 33


def frame_indices(model, win, cond, row):
    _, mode = COND[cond]
    c = prefix(row, win)
    return D.native_indices(c, mode) if KIND[model] == 'store' else D.source_indices(c, mode, 32)


def _set(cond, row):
    set_name, _ = COND[cond]
    return 'anchor_friction' if row.get('set') == 'anchor_friction' else set_name


def _path(model, win, cond, row):
    set_name, mode = _set(cond, row), COND[cond][1]
    if KIND[model] == 'frame':
        return FE / set_name / 'perframe' / f'{model}_frame' / f"{row['episode_id']}.npz"
    if KIND[model] == 'venc':
        return FE / set_name / 'w32/venc' / model / 'main' / f"{row['episode_id']}.npz"
    group = 'e0' if mode == 'ordered' else ('rv' if mode == 'reverse' else 'e12')
    return FE / set_name / 'w33/store' / model / group / f"{row['episode_id']}.npz"


def load(model, win, cond, rs, positions=None, dtype=np.float64):
    assert cond in COND and win == WINDOW[model], (model, win, cond)
    assert rs, 'cannot load an empty row list'
    mode = COND[cond][1]
    kind = KIND[model]
    vals, axis = [], None
    for r in rs:
        with np.load(_path(model, win, cond, r), allow_pickle=False) as d:
            id_key = 'sample_id' if kind == 'venc' else 'episode_id'
            assert str(d[id_key]) == r['episode_id']
            if kind == 'frame':
                a = [str(s) for s in d['axis']]
                idx = frame_indices(model, win, cond, r)
                assert idx.max() < d['target'].shape[0]
                v = d['target'][idx].astype(np.float64).mean(0)
            else:
                assert int(d['prefix_frames']) == prefix(r, win), (r['episode_id'], int(d['prefix_frames']))
                assert np.array_equal(d[f'{mode}_source_indices'], frame_indices(model, win, cond, r))
                a = [str(s) for s in d['layer_names' if kind == 'venc' else 'feature_axis']]
                v = d[f'{mode}_target']
            if axis is None:
                axis = a
            assert a == axis, f"{r['episode_id']}: mismatched layer axis"
            vals.append(np.asarray(v, dtype=dtype))
    x = np.stack(vals)
    assert np.isfinite(x).all()
    if kind == 'store':
        sig = {SIGSTAR[model][r['task']] for r in rs}
        assert len(sig) == 1
        sig = sig.pop()
        keep = [i for i, n in enumerate(axis) if n.split('/', 1)[0] == sig]
        assert keep, f'{model}: missing selected noise {sig}'
        x, axis = x[:, keep], [axis[i] for i in keep]
    if positions is not None:
        keep = [axis.index(p) if p in axis else [n.split('/', 1)[-1] for n in axis].index(p) for p in positions]
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def count(model, cond='normal', task='material'):
    win = WINDOW[model]
    rs = rows(task, win, cond)
    return sum(_path(model, win, cond, r).exists() for r in rs), len(rs)
