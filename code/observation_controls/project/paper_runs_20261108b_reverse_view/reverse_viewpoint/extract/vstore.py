"""an earlier pipeline stage (paper_runs_20261108b_reverse_view = T5): same role as the night round's temporal_controls/extract/pstore.py
(route B's Genesis store to our feature root + set the observation window), plus the camera view.

  V_WIN=w32 : prefix_frames := 32 (frames 0..31; 32-frame models). reverse = 31..0.
  V_WIN=w33 : prefix_frames := 33 (frames 0..32; LTX-2.5 / Cosmos native layout). reverse = 32..0.
  V_VIEW=orig | yaw35 | elev15 : orig = Genesis main package video (as the night round);
        yaw35 / elev15 = genesis_extension_pack/01_data/01_new_viewpoints/<view>/<episode>/video.npz (same trajectory
        re-rendered by pose replay; 33 frames stored = frames 0..32 of the original). row['video_sha'] := camera video sha
        (samples.json video_ref.sha256), D.episode_dir(row) := camera episode dir. Labels / splits / groups = main manifest.
  V_TASKS=mass,friction,kinematics (default) : rows of these batches only (manifest order) when load_manifest(None).
  S.FEATURE_ROOT -> T5/features/genesis_rv/<V_VIEW>/<V_WIN>/store  (layout <row_model>/<group>/<episode>.npz, fp16 = tstore)
Import this BEFORE the extractor touches `store` / `data`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T = ROOT / 'paper_runs_20261105'
T5 = ROOT / 'paper_runs_20261108b_reverse_view'
SUP = ROOT / 'genesis_extension_pack'
_BEXT = str(T / 'base_pipeline/extract_c')
if _BEXT not in sys.path:
    sys.path.append(_BEXT)
assert os.environ.get('B_GENESIS_DATASET', 'main') == 'main'
import tstore as _ts
from tstore import shard_rows
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

WIN = os.environ.get('V_WIN', '')
VIEW = os.environ.get('V_VIEW', '')
assert WIN in ('w32', 'w33'), 'set V_WIN=w32|w33'
assert VIEW in ('orig', 'yaw35', 'elev15'), 'set V_VIEW=orig|yaw35|elev15'
TASKS = [t for t in os.environ.get('V_TASKS', 'mass,friction,kinematics').split(',') if t]
FEAT = T5 / 'features/genesis_rv' / VIEW / WIN
S.FEATURE_ROOT = FEAT / 'store'
S.PID_DIR = T5 / 'reverse_viewpoint/pids'
S.LOG_DIR = T5 / 'reverse_viewpoint/logs_store'
S.RESULT_ROOT = T5 / 'results/_V_unused'
_orig_load_manifest = D.load_manifest
_orig_episode_dir = D.episode_dir
_orig_load_visible = D.load_visible


def camera_index(view):
    out = {}
    for r in json.loads((SUP / '02_labels_and_splits/camera/samples.json').read_text(encoding='utf-8-sig')):
        if r['view'] == view:
            out[r['source_episode_id']] = r
    assert len(out) == 1332, (view, len(out))
    return out


CAM = camera_index(VIEW) if VIEW != 'orig' else None


def window_prefix(row):
    if row['task'] == 'gravity':
        return int(row['prefix_frames'])
    return 32 if WIN == 'w32' else 33


def load_manifest_V(task=None, verify_sha=True):
    rows = _orig_load_manifest(task, verify_sha)
    for r in rows:
        c = window_prefix(r)
        r['manifest_prefix_frames'] = int(r['prefix_frames'])
        r['prefix_frames'] = c
        r['observation_seconds'] = (c - 1) / 32.0
        r['view'] = VIEW
        if CAM is not None:
            cr = CAM[r['episode_id']]
            assert cr['task'] == r['task'] and cr['trajectory_id'] == r['trajectory_id'] and str(cr['group_id']) == str(r['group'])
            assert {str(k): v for k, v in cr['splits'].items()} == {str(k): v for k, v in r['splits'].items()}
            r['original_video_sha'] = r['video_sha']
            r['video_sha'] = cr['video_ref']['sha256']
    if TASKS and task is None:
        rows = [r for r in rows if r['task'] in TASKS]
    return rows


def episode_dir_V(row):
    if row.get('view', 'orig') == 'orig' or CAM is None:
        return _orig_episode_dir(row)
    return SUP / '01_data/01_new_viewpoints' / row['view'] / row['episode_id']


def load_visible_V(row, verify=True, future=None):
    """camera archives hold exactly frames 0..32 (no future suffix): allow prefix <= 33 there."""
    if row.get('view', 'orig') == 'orig' or CAM is None:
        return _orig_load_visible(row, verify, future)
    assert future is None
    path = episode_dir_V(row) / 'video.npz'
    h = D.file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as d:
        assert len(d['rgb']) == 33 and c <= 33, (len(d['rgb']), c)
        return d['rgb'][:c].copy(), d['target_mask'][:c].copy(), h


D.load_manifest = load_manifest_V
D.episode_dir = episode_dir_V
D.load_visible = load_visible_V
