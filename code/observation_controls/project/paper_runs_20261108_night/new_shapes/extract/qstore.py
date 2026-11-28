"""an earlier pipeline stage (paper_runs_20261108_night): route the Genesis extractors (P's copies, which import B's store read-only) to Q's
datasets and to T4/features/Q_<dataset>/<window>/store.

  Q_DATASET=shape : the 840 new-shape videos = genesis_new_shapes_pack
                    (02_labels_and_splits/manifest_shape.json: friction 128x2 + kinematics 192x2 = 640)
                    + 05_mass_batch_supplement/02_labels_and_splits/manifest_mass_shape.json (mass 100x2 = 200).
  Q_DATASET=spins : the ABO turntable-video subset cached by new_shapes/spins/make_spins_cache.py as <cache>/<spin_id>/video.npz
                    (rgb (34,384,384,3) uint8 = frames 0..33 white-letterboxed to a square and resized to 384,
                    target_mask (34,384,384) uint8 = the spins protocol's object mask, same geometry).
  Q_WIN=w32 | w33 : prefix_frames := 32 (frames 0..31, 32-frame models) or 33 (frames 0..32, LTX-2.5 / Cosmos), i.e. the
                    same window rule as P (pstore.py) on the main set.
Patches mass_probe.genesis.data: load_manifest, episode_dir, load_visible (sha-checked), smoke_rows; store.FEATURE_ROOT.
Import this BEFORE the extractor touches `store` / `data` (Q's extractor copies do: `import qstore as tstore`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T = ROOT / 'paper_runs_20261105'
T4 = ROOT / 'paper_runs_20261108_night'
PKG_NEW = ROOT / 'genesis_new_shapes_pack'
SUB_MASS = PKG_NEW / '05_mass_batch_supplement'
SPINS_CACHE = T4 / 'features/Q_spins_frames'
SPINS_MANIFEST = T4 / 'new_shapes/spins/spins_subset_manifest.json'
_BEXT = str(T / 'base_pipeline/extract_c')
if _BEXT not in sys.path:
    sys.path.append(_BEXT)
assert os.environ.get('B_GENESIS_DATASET', 'main') == 'main'
import tstore as _ts
from tstore import shard_rows
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

DATASET = os.environ.get('Q_DATASET', '')
WIN = os.environ.get('Q_WIN', '')
assert DATASET in ('shape', 'spins'), 'set Q_DATASET=shape|spins'
assert WIN in ('w32', 'w33'), 'set Q_WIN=w32|w33'
PREFIX = 32 if WIN == 'w32' else 33
S.FEATURE_ROOT = T4 / 'features' / f'Q_{DATASET}' / WIN / 'store'
S.PID_DIR = T4 / 'new_shapes/pids'
S.LOG_DIR = T4 / 'new_shapes/logs_store'
S.RESULT_ROOT = T4 / 'results/_Q_unused'


def shape_rows():
    a = json.loads((PKG_NEW / '02_labels_and_splits' / 'manifest_shape.json').read_text())
    for r in a:
        r['video_path'] = str(PKG_NEW / '01_data' / r['task'] / r['episode_id'] / 'video.npz')
    b = json.loads((SUB_MASS / '02_labels_and_splits' / 'manifest_mass_shape.json').read_text())
    for r in b:
        r['video_path'] = str(SUB_MASS / '01_data' / r['task'] / r['episode_id'] / 'video.npz')
    rows = a + b
    assert len(a) == 640 and len(b) == 200 and len({r['episode_id'] for r in rows}) == 840
    return rows


def spins_rows():
    rows = json.loads(SPINS_MANIFEST.read_text())['rows']
    for r in rows:
        r['video_path'] = str(SPINS_CACHE / r['episode_id'] / 'video.npz')
    return rows


_CACHE = {}


def load_manifest_Q(task=None, verify_sha=True):
    if 'rows' not in _CACHE:
        rows = shape_rows() if DATASET == 'shape' else spins_rows()
        for r in rows:
            r['manifest_prefix_frames'] = int(r.get('prefix_frames', PREFIX))
            r['prefix_frames'] = PREFIX
            r['observation_seconds'] = (PREFIX - 1) / 32.0
            r['dataset'] = f'Q_{DATASET}'
        _CACHE['rows'] = rows
    return [dict(r) for r in _CACHE['rows'] if task is None or r['task'] == task]


def episode_dir_Q(row):
    return Path(row['video_path']).parent


def load_visible_Q(row, verify=True, future=None):
    assert future is None
    path = Path(row['video_path'])
    h = D.file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as d:
        assert c < len(d['rgb'])
        return d['rgb'][:c].copy(), d['target_mask'][:c].copy(), h


D.load_manifest = load_manifest_Q
D.episode_dir = episode_dir_Q
D.load_visible = load_visible_Q
D.smoke_rows = lambda: load_manifest_Q()[:4]

_orig_selected_sigma = S.selected_sigma


def selected_sigma_Q(model, task):
    return 't420' if task == 'spins' else _orig_selected_sigma(model, task)


S.selected_sigma = selected_sigma_Q
