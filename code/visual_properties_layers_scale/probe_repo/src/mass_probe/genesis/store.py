"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np

from .data import ROOT, file_sha

FEATURE_ROOT = ROOT / 'first_round/features/genesis'
RESULT_ROOT = ROOT / 'first_round/results/genesis_probe'
LOG_DIR = ROOT / 'diffusion_encoder/logs/genesis'
PID_DIR = LOG_DIR / 'pids'
SELECTED_SIGMA = LOG_DIR / 'selected_sigma.json'

SIGMA_GRID = {'t0': 0.0, 't150': 0.150, 't255': 0.255, 't420': 0.420, 't671': 0.671}
NOISE_SEEDS = (1000, 1001, 1002, 1003)
POOLS = ('target', 'global', 'delta')
_KEY = re.compile(r'^(ordered|static|terminal|shuffle|reverse)_(target|global|delta|source_indices)$')



def feature_key(task: str, mode: str) -> str:
    """(Original non-English docstring omitted in the public release.)"""
    pool = 'delta' if task == 'direction' else 'target'
    return 'ordered_global' if mode == 'global' else f'{mode}_{pool}'


def make_axis(layer_names: list[str], sigma_keys: list[str] | None = None) -> list[str]:
    """(Original non-English docstring omitted in the public release.)"""
    if not sigma_keys:
        return list(layer_names)
    for s in sigma_keys:
        assert s in SIGMA_GRID, s
    return [f'{s}/{l}' for s in sigma_keys for l in layer_names]


def parse_axis(name: str) -> tuple[str | None, str]:
    return tuple(name.split('/', 1)) if '/' in name else (None, name)



def feature_dir(model: str, group: str = 'e0') -> Path:
    return FEATURE_ROOT / model / group


def episode_path(model: str, row: dict, group: str = 'e0') -> Path:
    return feature_dir(model, group) / f"{row['episode_id']}.npz"


def write_protocol(model: str, protocol: dict, group: str = 'e0') -> str:
    """(Original non-English docstring omitted in the public release.)"""
    path = FEATURE_ROOT / model / f'feature_protocol_{group}.json'
    proto = json.loads(json.dumps(protocol))
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert old == proto, f'{path} exists with different content: a protocol change must not be appended to old features (use a new group name, or delete the old directory and log it)'
    else:
        dump_json(path, proto)
    return file_sha(path)


def dump_json(path, obj):
    """(Original non-English docstring omitted in the public release.)"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)



def is_done(path, row: dict, protocol_sha: str, keys=None) -> bool:
    """(Original non-English docstring omitted in the public release.)"""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            ok = (str(d['episode_id']) == row['episode_id'] and str(d['video_sha']) == row['video_sha']
                  and str(d['protocol_sha']) == protocol_sha)
            if ok and keys:
                ok = all(k in d.files for k in keys)
        return bool(ok)
    except Exception:
        return False


def save_episode(path, row: dict, arrays: dict, protocol_sha: str, feature_axis: list[str]):
    """(Original non-English docstring omitted in the public release.)"""
    path = Path(path)
    out = {}
    n_axis = len(feature_axis)
    for k, v in arrays.items():
        assert _KEY.match(k), f'illegal key name {k} (expected {{mode}}_{{target|global|delta|source_indices}})'
        v = np.asarray(v)
        if k.endswith('_source_indices'):
            out[k] = v.astype('int64')
        else:
            assert v.ndim == 2 and v.shape[0] == n_axis, f'{k} shape {v.shape} does not match feature_axis length {n_axis}'
            assert np.isfinite(v).all(), f'{k} contains non-finite values'
            out[k] = v.astype('float32')
    modes = {k.rsplit('_', 1)[0] for k in out if not k.endswith('_source_indices')}
    for mode in modes:
        for p in POOLS:
            assert f'{mode}_{p}' in out, f'{mode} missing {mode}_{p}'
        assert f'{mode}_source_indices' in out, f'missing {mode}_source_indices'
    out.update(episode_id=np.array(row['episode_id']), video_sha=np.array(row['video_sha']),
               prefix_frames=np.array(int(row['prefix_frames'])), protocol_sha=np.array(protocol_sha),
               feature_axis=np.array(feature_axis))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **out)
        f.flush()
        os.fsync(f.fileno())
    with np.load(tmp, allow_pickle=False) as d:
        for k, v in out.items():
            assert np.array_equal(d[k], v), f'read-back check failed {k}'
    os.replace(tmp, path)


def _find_group(model: str, row: dict, key: str, group: str | None):
    if group is not None:
        return group
    base = FEATURE_ROOT / model
    for g in sorted(p.name for p in base.iterdir() if p.is_dir()):
        f = base / g / f"{row['episode_id']}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                if key in d.files:
                    return g
    raise FileNotFoundError(f'{model}: no features containing {key} ({row["episode_id"]})')


def load_features(model: str, rows: list[dict], key: str, group: str | None = None,
                  protocol_sha: str | None = None, axis_filter=None):
    """(Original non-English docstring omitted in the public release.)"""
    group = _find_group(model, rows[0], key, group)
    values, axis = [], None
    for row in rows:
        with np.load(episode_path(model, row, group), allow_pickle=False) as d:
            assert str(d['episode_id']) == row['episode_id']
            assert int(d['prefix_frames']) == int(row['prefix_frames'])
            if protocol_sha is not None:
                assert str(d['protocol_sha']) == protocol_sha
            a = [str(s) for s in d['feature_axis']]
            if axis is None:
                axis = a
            assert a == axis, 'inconsistent feature_axis within one task'
            v = d[key]
            assert v.shape[0] == len(axis) and np.isfinite(v).all()
            values.append(v)
    x = np.stack(values).astype('float64')
    if axis_filter is not None:
        f = (lambda n: parse_axis(n)[0] == axis_filter) if isinstance(axis_filter, str) else axis_filter
        keep = [i for i, n in enumerate(axis) if f(n)]
        assert keep, f'axis_filter {axis_filter} matches no pseudo-layer'
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def selected_sigma(model: str, task: str) -> str | None:
    """(Original non-English docstring omitted in the public release.)"""
    if not SELECTED_SIGMA.exists():
        raise FileNotFoundError('selected_sigma.json not generated yet (wait for the E0 readout)')
    return json.loads(SELECTED_SIGMA.read_text())[model].get(task)



class StopFlag:
    """(Original non-English docstring omitted in the public release.)"""

    def __init__(self):
        self.requested = False
        self.signal = None
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum, _frame):
        self.requested, self.signal = True, signum
        print(f'[StopFlag] received signal {signum}; exiting after the current episode', flush=True)


def write_pid(executor: str, task: str) -> Path:
    """(Original non-English docstring omitted in the public release.)"""
    PID_DIR.mkdir(parents=True, exist_ok=True)
    p = PID_DIR / f'{executor}_{task}.pid'
    cmd = Path(f'/proc/{os.getpid()}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    p.write_text(f'{os.getpid()}\n{time.strftime("%Y-%m-%d %H:%M:%S")}\n{cmd}\n')
    return p


def progress(model: str, rows: list[dict], group: str, protocol_sha: str, keys=None) -> tuple[int, int]:
    """(Original non-English docstring omitted in the public release.)"""
    done = sum(is_done(episode_path(model, r, group), r, protocol_sha, keys) for r in rows)
    return done, len(rows)
