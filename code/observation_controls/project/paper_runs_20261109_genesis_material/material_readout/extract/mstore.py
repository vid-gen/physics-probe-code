"""Material manifest adapter; import before any shared extractor touches data/store.

Only this module translates renderer records. M_SET selects the camera/shape,
M_WIN selects 32 or 33 visible frames, M_MANIFEST optionally selects a manifest.
anchor_friction uses precisely the locked main manifest's 128 friction records.
"""
from __future__ import annotations

import json
import fcntl
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T6 = Path(__file__).resolve().parents[2]
PK = ROOT / 'genesis_material_pack'
SETS = ('orig', 'yaw35', 'elev15', 'box', 'cylinder', 'anchor_friction')
SET = os.environ.get('M_SET', 'orig')
WIN = os.environ.get('M_WIN', 'w32')
assert SET in SETS, f'M_SET must be one of {SETS}'
assert WIN in ('w32', 'w33'), 'M_WIN=w32|w33 required'
MANIFEST = Path(os.environ.get('M_MANIFEST', str(PK / '02_labels_and_splits/manifest_material.json')))
FEAT = T6 / 'features/genesis_mat' / SET / WIN
assert os.environ.get('B_GENESIS_DATASET', 'main') == 'main'
sys.dont_write_bytecode = True
sys.path.append(str(ROOT / 'paper_runs_20261105/base_pipeline/extract_c'))
import tstore as _ts
from tstore import shard_rows
from mass_probe.genesis import data as D, store as S

_orig_load_manifest = D.load_manifest
_orig_episode_dir = D.episode_dir
_orig_load_visible = D.load_visible
S.FEATURE_ROOT = FEAT / 'store'
S.PID_DIR = T6 / 'material_readout/pids'
S.LOG_DIR = T6 / 'material_readout/logs_store'
S.RESULT_ROOT = T6 / 'M/unused_results'
S.SELECTED_SIGMA = Path(__file__).with_name('selected_sigma_material.json')
_orig_write_protocol = S.write_protocol


def write_protocol_locked(model, protocol, group='e0'):
    """Serialize shared protocol creation without changing its bytes or SHA.

    The inherited JSON writer uses a fixed .tmp path. Disjoint episode shards
    may start simultaneously, so lock the model/group before that writer runs.
    """
    assert Path(model).name == model and Path(group).name == group
    directory = S.FEATURE_ROOT / model
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'feature_protocol_{group}.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _orig_write_protocol(model, protocol, group)


S.write_protocol = write_protocol_locked


def window_prefix(row, win=WIN):
    return 32 if win == 'w32' else 33


def anchor_rows(win=WIN, verify_sha=True):
    """Do not substitute a supplement or truncate: exact 128-row original order."""
    rows = _orig_load_manifest('friction', verify_sha)
    assert len(rows) == 128 and len({r['episode_id'] for r in rows}) == 128
    for row in rows:
        row['manifest_prefix_frames'] = int(row['prefix_frames'])
        row['prefix_frames'] = window_prefix(row, win)
        row['observation_seconds'] = (row['prefix_frames'] - 1) / 32.0
        row['set'] = 'anchor_friction'
        row['view'] = 'orig'
        row['video_path'] = str(_orig_episode_dir(row) / 'video.npz')
    return rows


def _resolve_video(raw, set_name, manifest_path=MANIFEST):
    if raw.get('video_path'):
        path = Path(raw['video_path'])
        return path if path.is_absolute() else manifest_path.parent / path
    if raw.get('episode_dir'):
        path = Path(raw['episode_dir']) / 'video.npz'
        return path if path.is_absolute() else manifest_path.parent / path
    return PK / '01_data' / set_name / str(raw['episode_id']) / 'video.npz'


def material_rows(set_name=SET, win=WIN, manifest=None):
    """Central renderer-to-extractor translation, preserving manifest row order."""
    path = Path(manifest) if manifest else MANIFEST
    payload = json.loads(path.read_text(encoding='utf-8-sig'))
    raw_rows = payload['rows'] if isinstance(payload, dict) else payload
    assert isinstance(raw_rows, list), f'{path}: expected JSON list or {{rows: [...]}}'
    all_idx = sorted({int(r['material_idx']) for r in raw_rows})
    idx_map = {v: i for i, v in enumerate(all_idx)}
    names = {int(r['material_idx']): str(r['material']) for r in raw_rows}
    assert len(names) == len({r['material'] for r in raw_rows}), 'material names/indices must be one-to-one'
    out = []
    for raw in raw_rows:
        if raw.get('set', raw.get('view', 'orig')) != set_name:
            continue
        r = dict(raw)
        r['set'] = set_name
        r['view'] = set_name
        r['task'] = 'material'
        r['episode_id'] = str(raw['episode_id'])
        r['trajectory_id'] = str(raw['trajectory_id'])
        assert Path(r['episode_id']).name == r['episode_id'] and r['episode_id'] not in ('.', '..')
        r['group'] = int(raw.get('group', raw.get('group_id')))
        r['splits'] = {str(k): v for k, v in raw['splits'].items()}
        assert all(r['splits'][str(s)] in ('train', 'val', 'test') for s in (91801, 91802, 91803))
        r['manifest_material_idx'] = int(raw['material_idx'])
        r['material_idx'] = idx_map[int(raw['material_idx'])]
        r['class_idx'] = r['material_idx']
        r['n_classes'] = len(all_idx)
        r['class_names'] = [names[i] for i in all_idx]
        r['manifest_prefix_frames'] = int(raw.get('prefix_frames', 33))
        r['prefix_frames'] = window_prefix(r, win)
        r['frames'] = int(raw.get('frames', 65))
        r['fps'] = float(raw.get('fps', 32))
        r['observation_seconds'] = (r['prefix_frames'] - 1) / r['fps']
        r['video_path'] = str(_resolve_video(raw, set_name, path))
        r['video_sha'] = str(raw['video_sha'])
        assert r['frames'] >= 33
        out.append(r)
    assert out, f'{path}: no records for set={set_name}'
    assert len({r['episode_id'] for r in out}) == len(out), f'duplicate episode in set={set_name}'
    return out


def load_manifest_M(task=None, verify_sha=True):
    if SET == 'anchor_friction':
        assert task in (None, 'friction', 'material'), task
        return anchor_rows(WIN, verify_sha)
    assert task in (None, 'material'), task
    return material_rows(SET, WIN)


def episode_dir_M(row):
    return Path(row['video_path']).parent if row.get('video_path') else _orig_episode_dir(row)


def load_visible_M(row, verify=True, future=None):
    path = episode_dir_M(row) / 'video.npz'
    h = D.file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as data:
        assert len(data['rgb']) == len(data['target_mask']) and len(data['rgb']) >= c
        if future is not None:
            assert future in ('random', 'invert') and len(data['rgb']) > c
        return data['rgb'][:c].copy(), data['target_mask'][:c].copy(), h


D.load_manifest = load_manifest_M
D.episode_dir = episode_dir_M
D.load_visible = load_visible_M
D.smoke_rows = lambda: load_manifest_M()[:1]
