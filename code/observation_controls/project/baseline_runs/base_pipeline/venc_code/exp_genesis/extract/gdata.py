"""Genesis datasets for the venc extractor: main (10.9 package, 1332), camera (2664), shape (320).

Only reads. Protocol sources (read-only, see report.md section 1):
  PKG/03_code_and_protocol/motion_encoders_32x384/genesis_core/extract.py  (sampling, prefix, modes, pooling)
  CO/src/mass_probe/genesis/data.py  (copy of the same rules; manifest = 04_index_and_audit/locked_manifest.json)
  SUP/tools/read_dataset.py           (file references, visible prefix)

Every sample dict has:
  sample_id, file_id (relative feature path without .npz), dataset, task, prefix_frames,
  video_path, video_sha, encoder_source_indices (32 slots), group, trajectory_id, splits (main/camera) or split (shape),
  labels (dict), extra (view/shape/...), raw (original record).
"""
from __future__ import annotations

import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
PKG = ROOT / 'genesis_controlled_pack'
SUP = ROOT / 'genesis_extension_pack'
CO_SRC = ROOT / 'dinov3' / 'core' / 'src'
DATASETS = ('main', 'camera', 'shape', 'p14')
FRAMES, SIZE = 32, 384
MODES = ('ordered', 'static', 'terminal', 'shuffle', 'reverse')
DEFAULT_MODES = {
    'main': ['ordered', 'static', 'terminal', 'shuffle', 'reverse'],
    'camera': ['ordered', 'terminal'],
    'shape': ['ordered'],
    'p14': ['ordered', 'static', 'terminal'],
}
EXPECTED_COUNTS = {'main': 1332, 'camera': 2664, 'shape': 320, 'p14': 256}

sys.dont_write_bytecode = True
if str(CO_SRC) not in sys.path:
    sys.path.insert(0, str(CO_SRC))
from mass_probe.genesis import data as D

_CACHE: dict = {}


def file_sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def _read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def _resolve(ref: dict) -> Path:
    """Same rule as SUP/tools/read_dataset.py resolve_file (supplement | controlled_baseline), no escaping."""
    if ref['root'] == 'supplement':
        root = SUP.resolve()
    elif ref['root'] == 'controlled_baseline':
        root = PKG.resolve()
    else:
        raise ValueError(ref['root'])
    p = (root / ref['path']).resolve()
    if not p.is_relative_to(root):
        raise ValueError('file reference escapes package root')
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def _main_rows():
    out = []
    for r in D.load_manifest():
        c = int(r['prefix_frames'])
        out.append(dict(sample_id=r['episode_id'], file_id=r['episode_id'], dataset='main', task=r['task'],
                        prefix_frames=c, video_path=str(D.episode_dir(r) / 'video.npz'), video_sha=r['video_sha'],
                        encoder_source_indices=D.sample_indices(c).tolist(), group=str(r['group']),
                        trajectory_id=r['trajectory_id'], splits={str(k): v for k, v in r['splits'].items()},
                        split=None, labels={k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                        extra=dict(view='original'), raw=r))
    return out


def _camera_rows():
    out = []
    for r in _read_json(SUP / '02_labels_and_splits' / 'camera' / 'samples.json'):
        view, ep = r['view'], r['source_episode_id']
        assert r['sample_id'] == f'{view}::{ep}', r['sample_id']
        out.append(dict(sample_id=r['sample_id'], file_id=f'{view}/{ep}', dataset='camera', task=r['task'],
                        prefix_frames=int(r['prefix_frames']), video_path=str(_resolve(r['video_ref'])),
                        video_sha=r['video_ref']['sha256'], encoder_source_indices=list(r['encoder_source_indices']),
                        group=str(r['group_id']), trajectory_id=r['trajectory_id'],
                        splits={str(k): v for k, v in r['splits'].items()}, split=None, labels=dict(r['labels']),
                        extra=dict(view=view, source_episode_id=ep, source_partition=r.get('source_partition')),
                        raw=r))
    return out


def _shape_rows():
    out = []
    for r in _read_json(SUP / '02_labels_and_splits' / 'shape' / 'samples.json'):
        out.append(dict(sample_id=r['sample_id'], file_id=r['sample_id'], dataset='shape', task=r['task'],
                        prefix_frames=int(r['prefix_frames']), video_path=str(_resolve(r['video_ref'])),
                        video_sha=r['video_ref']['sha256'], encoder_source_indices=list(r['encoder_source_indices']),
                        group=str(r['group_id']), trajectory_id=r['trajectory_id'], splits=None, split=r['split'],
                        labels=dict(r['labels']),
                        extra=dict(shape=r['shape'], condition_id=r['condition_id'], branch=r['branch'],
                                   episode_id=r['episode_id']),
                        raw=r))
    return out


def _p14_rows():
    T = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'baseline_runs'))
    out = []
    for r in _read_json(T / 'B/p14/manifest_p14.json'):
        c = int(r['prefix_frames'])
        out.append(dict(sample_id=r['episode_id'], file_id=r['episode_id'], dataset='p14', task=r['task'],
                        prefix_frames=c, video_path=str(T / 'B/p14/data' / r['task'] / r['episode_id'] / 'video.npz'),
                        video_sha=r['video_sha'], encoder_source_indices=D.sample_indices(c).tolist(), group=str(r['group']),
                        trajectory_id=r['trajectory_id'], splits={str(k): v for k, v in r['splits'].items()}, split=None,
                        labels={k: v for k, v in r.items() if not isinstance(v, (dict, list))}, extra=dict(view='original'), raw=r))
    return out


def samples(dataset: str) -> list[dict]:
    """Canonical order: main = locked manifest order; camera/shape = samples.json order."""
    if dataset not in _CACHE:
        rows = {'main': _main_rows, 'camera': _camera_rows, 'shape': _shape_rows, 'p14': _p14_rows}[dataset]()
        assert len(rows) == EXPECTED_COUNTS[dataset], (dataset, len(rows))
        assert len({r['sample_id'] for r in rows}) == len(rows)
        assert len({r['file_id'] for r in rows}) == len(rows)
        for r in rows:
            assert r['encoder_source_indices'] == D.sample_indices(r['prefix_frames']).tolist(), r['sample_id']
        _CACHE[dataset] = rows
    return [dict(r) for r in _CACHE[dataset]]


def load_visible(row: dict, verify: bool = True, future: str | None = None):
    """(rgb[:c] uint8, mask[:c] uint8, video_sha). Only the visible prefix ever leaves this function.

    future='random'|'invert': perturb frames >= c first (and zero their mask), then cut -- isolation check
    (only possible where the archive stores frames beyond the prefix: main, shape).
    """
    path = Path(row['video_path'])
    h = file_sha(path) if verify else row['video_sha']
    c = int(row['prefix_frames'])
    with np.load(path, allow_pickle=False) as d:
        n = len(d['rgb'])
        if row['dataset'] == 'camera':
            assert n == c, f'camera archive must hold exactly the prefix ({n} vs {c})'
        else:
            assert c < n, f'{row["dataset"]} archive must have a future suffix ({n} vs {c})'
        if future is None:
            return d['rgb'][:c].copy(), d['target_mask'][:c].copy(), h
        rgb, mask = d['rgb'].copy(), d['target_mask'].copy()
    if c >= len(rgb):
        raise ValueError('no future frames to perturb')
    if future == 'random':
        rgb[c:] = np.random.default_rng(1001).integers(0, 256, rgb[c:].shape, dtype='uint8')
    elif future == 'invert':
        rgb[c:] = 255 - rgb[c:]
    else:
        raise ValueError(future)
    mask[c:] = 0
    return rgb[:c].copy(), mask[:c].copy(), h


def source_indices(prefix: int, mode: str) -> np.ndarray:
    """Old 32-slot indices relative to the visible prefix (static/terminal = single frame x32, as extract.py)."""
    return D.source_indices(prefix, mode, FRAMES)


def feature_key(task: str, mode: str = 'ordered') -> str:
    """readouts.py:46-48: direction uses the late-minus-early pool, all other tasks the target pool."""
    return 'ordered_global' if mode == 'global' else f"{mode}_{'delta' if task == 'direction' else 'target'}"
