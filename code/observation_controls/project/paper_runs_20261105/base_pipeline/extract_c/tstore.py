"""Route the shared store (dinov3/core/src/mass_probe/genesis/store.py, imported read-only) to T.

Import this module BEFORE the extractor uses `store`:
  * FEATURE_ROOT -> T/features/genesis  (layout <model>/<group>/<episode>.npz, unchanged)
  * PID_DIR / LOG_DIR (writes) -> T/base_pipeline/pids, T/base_pipeline/logs_store   (SELECTED_SIGMA stays the original file: read-only input)
  * save_episode: same checks / atomic write as the original, but stores pooled arrays as float16
    (plan sec 3 "特征：fp16"); a key whose |x| max >= 6e4 is kept float32 (overflow guard, logged).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T = ROOT / 'paper_runs_20261105'
for p in (str(ROOT / 'dinov3/core/src'),):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('MASS_PROBE_ROOT', str(ROOT))

from mass_probe.genesis import store as S

S.FEATURE_ROOT = T / 'features/genesis'
S.PID_DIR = T / 'base_pipeline/pids'
S.LOG_DIR = T / 'base_pipeline/logs_store'
S.SELECTED_SIGMA = T / 'base_pipeline/extract_c/selected_sigma_orig.json'
S.RESULT_ROOT = T / 'results/_B_er_unused'
FP16_MAX = 6.0e4
_orig_save = S.save_episode


def save_episode_fp16(path, row, arrays, protocol_sha, feature_axis):
    path = Path(path)
    out = {}
    n_axis = len(feature_axis)
    fallback = []
    for k, v in arrays.items():
        assert S._KEY.match(k), f'bad key {k}'
        v = np.asarray(v)
        if k.endswith('_source_indices'):
            out[k] = v.astype('int64')
            continue
        assert v.ndim == 2 and v.shape[0] == n_axis, f'{k} shape {v.shape} vs axis {n_axis}'
        assert np.isfinite(v).all(), f'{k} non-finite'
        if np.abs(v).max() < FP16_MAX:
            out[k] = v.astype('float16')
        else:
            out[k] = v.astype('float32')
            fallback.append(k)
    modes = {k.rsplit('_', 1)[0] for k in out if not k.endswith('_source_indices')}
    for mode in modes:
        for p in S.POOLS:
            assert f'{mode}_{p}' in out, f'{mode} missing {p}'
        assert f'{mode}_source_indices' in out
    out.update(episode_id=np.array(row['episode_id']), video_sha=np.array(row['video_sha']),
               prefix_frames=np.array(int(row['prefix_frames'])), protocol_sha=np.array(protocol_sha),
               feature_axis=np.array(feature_axis))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as f:
        np.savez(f, **out)
        f.flush()
        os.fsync(f.fileno())
    with np.load(tmp, allow_pickle=False) as d:
        for k, v in out.items():
            assert np.array_equal(d[k], v), f'read-back mismatch {k}'
    os.replace(tmp, path)
    if fallback:
        S.LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(S.LOG_DIR / 'fp32_fallback.jsonl', 'a') as fh:
            fh.write(json.dumps(dict(path=str(path), keys=fallback)) + '\n')


S.save_episode = save_episode_fp16


def shard_rows(rows, shard: str):
    k, n = (int(v) for v in shard.split('/'))
    assert 0 <= k < n
    return [r for i, r in enumerate(rows) if i % n == k]


_DS = os.environ.get('B_GENESIS_DATASET', 'main')
if _DS != 'main':
    from mass_probe.genesis import data as _D
    S.FEATURE_ROOT = T / f'features/genesis_{_DS}'

    def _rows_other():
        if _DS == 'p14':
            rows = json.loads((T / 'B/p14/manifest_p14.json').read_text())
            for r in rows:
                r['video_path'] = str(T / 'B/p14/data' / r['task'] / r['episode_id'] / 'video.npz')
                r['dataset'] = 'p14'
            return rows
        sys.path.insert(0, str(T / 'base_pipeline/venc_code/exp_genesis/extract'))
        import gdata as _G
        out = []
        for r in _G.samples(_DS):
            out.append(dict(r, episode_id=r['file_id'], observation_seconds=(int(r['prefix_frames']) - 1) / 32.0))
        return out

    _CACHE_ROWS = {}

    def load_manifest_other(task=None, verify_sha=True):
        if 'rows' not in _CACHE_ROWS:
            _CACHE_ROWS['rows'] = _rows_other()
        rows = _CACHE_ROWS['rows']
        if task is not None:
            rows = [r for r in rows if r['task'] == task]
        return json.loads(json.dumps(rows))

    def load_visible_other(row, verify=True, future=None):
        assert future is None
        path = Path(row['video_path'])
        h = _D.file_sha(path) if verify else row['video_sha']
        c = int(row['prefix_frames'])
        with np.load(path, allow_pickle=False) as d:
            n = len(d['rgb'])
            assert (n == c) if row.get('dataset') == 'camera' else (c < n), (row['episode_id'], n, c)
            return d['rgb'][:c].copy(), d['target_mask'][:c].copy(), h

    _D.load_manifest = load_manifest_other
    _D.load_visible = load_visible_other
    _D.smoke_rows = lambda: load_manifest_other()[:9]
