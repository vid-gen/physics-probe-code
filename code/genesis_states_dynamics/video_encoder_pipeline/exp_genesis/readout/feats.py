"""Feature access for the pipeline = thin wrapper over the pipeline's extract/features.load_features (interface in extract/README.md).

Feature root: the pipeline default (ROOT/features_venc/genesis) unless env GENESIS_FEATURE_ROOT is set (synthetic tests).
All arrays returned as float64 (N, L, D) in *main manifest order of the task* (= order readouts.run_feature expects).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXTRACT = HERE.parent / 'extract'
if str(EXTRACT) not in sys.path:
    sys.path.insert(0, str(EXTRACT))
import features as F
import gdata as G

TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
VIEWS = ['yaw35', 'elev15']
SEEDS = [91801, 91802, 91803]


def root():
    r = os.environ.get('GENESIS_FEATURE_ROOT')
    return Path(r) if r else None


def feature_key(task, mode):
    """readouts.feature_key: direction -> delta, others target; 'global' -> ordered_global."""
    pool = 'delta' if task == 'direction' else 'target'
    return 'ordered_global' if mode == 'global' else f'{mode}_{pool}'


def task_rows(task):
    """Locked manifest rows (deep copy, original order) of one task — identical to CO data.load_manifest(task)."""
    return G.D.load_manifest(task)


def layer_names(dataset, ckpt):
    return F.layer_names(dataset, ckpt, root())


def main_x(ckpt, task, key, rows=None):
    rows = rows or task_rows(task)
    ids = [r['episode_id'] for r in rows]
    X, got = F.load_features('main', ckpt, None, mode=key, sample_ids=ids, root=root())
    assert got == ids
    return X.astype(np.float64)


def camera_x(ckpt, view, task, key, rows=None):
    rows = rows or task_rows(task)
    ids = [f"{view}::{r['episode_id']}" for r in rows]
    X, got = F.load_features('camera', ckpt, None, mode=key, sample_ids=ids, root=root())
    assert got == ids
    return X.astype(np.float64)


def shape_rows(split='test'):
    return [r for r in G.samples('shape') if r['split'] == split]


def shape_x(ckpt, key, rows):
    ids = [r['sample_id'] for r in rows]
    X, got = F.load_features('shape', ckpt, None, mode=key, sample_ids=ids, root=root())
    assert got == ids
    return X.astype(np.float64)


def status(dataset, ckpt):
    return F.status(dataset, ckpt, root())
