"""Shim with the release `feats` interface (used by the copied run_camera_T.py / run_shape_T.py / fcal.py), backed by
B's feature layout: main = tfeats.load; camera/shape = T/features/genesis_{camera,shape}/<dir>/<group>/<file_id>.npz."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tfeats as TF

sys.path.insert(0, str(TF.T / 'B/venc_code/exp_genesis/extract'))
import gdata as G

TASKS = ['mass', 'force', 'friction', 'gravity', 'rotation', 'contact', 'direction', 'kinematics', 'acceleration']
VIEWS = ['yaw35', 'elev15']
SEEDS = TF.SEEDS
feature_key = TF.feature_key
task_rows = TF.task_rows


def main_x(ckpt, task, key, rows=None):
    return TF.load(ckpt, task, key, rows)[0]


def _other(dataset, ckpt, file_ids, key):
    layout, d, g0, g12 = TF.MODELS[ckpt]
    mode = key.rsplit('_', 1)[0]
    g = (g0 if mode.startswith('ordered') else g12) if layout == 'c' else dataset
    base = TF.T / f'features/genesis_{dataset}' / d / g
    vals = []
    for fid in file_ids:
        with np.load(base / f'{fid}.npz', allow_pickle=False) as z:
            vals.append(z[key])
    return np.stack(vals).astype(np.float64)


def camera_x(ckpt, view, task, key, rows=None):
    rows = rows or task_rows(task)
    return _other('camera', ckpt, [f"{view}/{r['episode_id']}" for r in rows], key)


def shape_rows(split='test'):
    return [r for r in G.samples('shape') if r['split'] == split]


def shape_x(ckpt, key, rows):
    return _other('shape', ckpt, [r['file_id'] for r in rows], key)
