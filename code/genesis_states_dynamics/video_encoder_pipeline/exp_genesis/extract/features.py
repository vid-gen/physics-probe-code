"""Read Genesis venc features (the pipeline). Pure numpy; importable from any env.

    import sys; sys.path.insert(0, (os.environ.get('CODE_ROOT', '<CODE_ROOT>') + '/video_encoder_pipeline/exp_genesis/extract'))
    from features import load_features, samples, layer_names, feature_key, status
    rows = samples('main')                                  # canonical order, labels/splits included
    X, ids = load_features('main', 'vjepa21_vitG', layer=27)  # (N, D) float32, ordered_target, all samples
    X, ids = load_features('main', 'vjepa21_vitG', None, mode='ordered', pool='delta')   # (N, L, D)
    X, ids = load_features('camera', 'videoprism_l', 'temporal_02', sample_ids=[...])
See README.md for the full interface.
"""
from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gdata as G

FEATURE_ROOT = G.ROOT / 'features_venc' / 'genesis'
POOLS = ('target', 'global', 'delta')
samples = G.samples
feature_key = G.feature_key


def _dir(dataset, ckpt, root=None):
    return Path(root or FEATURE_ROOT) / dataset / ckpt


def protocol(dataset, ckpt, root=None) -> dict:
    return json.loads((_dir(dataset, ckpt, root) / 'feature_protocol.json').read_text(encoding='utf-8'))


def layer_names(dataset, ckpt, root=None) -> list[str]:
    return list(protocol(dataset, ckpt, root)['layers'])


def status(dataset, ckpt, root=None) -> dict:
    """{'complete': bool, 'n_files': int, 'expected': int, 'modes': [...]} (COMPLETE.json written by the extractor)."""
    d = _dir(dataset, ckpt, root)
    n = sum(1 for _ in d.rglob('*.npz')) if d.exists() else 0
    modes = protocol(dataset, ckpt, root)['modes'] if (d / 'feature_protocol.json').exists() else []
    return dict(complete=(d / '_status' / 'COMPLETE.json').exists(), n_files=n,
                expected=G.EXPECTED_COUNTS[dataset], modes=modes)


def available_ids(dataset, ckpt, root=None) -> set[str]:
    d = _dir(dataset, ckpt, root)
    return {r['sample_id'] for r in G.samples(dataset) if (d / f"{r['file_id']}.npz").exists()}


def _layer_index(layer, names):
    if layer is None or isinstance(layer, (list, tuple)):
        return layer
    if isinstance(layer, str):
        return names.index(layer)
    i = int(layer)
    if not -len(names) <= i < len(names):
        raise IndexError(f'layer {i} out of range ({len(names)} layers)')
    return i


def load_features(dataset: str, ckpt: str, layer=None, mode: str = 'ordered', pool: str = 'target',
                  sample_ids=None, task: str | None = None, root=None, dtype=np.float32, strict=True):
    """Pooled features of one (dataset, ckpt).

    layer : int (0-based index into layer_names), str (layer name, e.g. 'blocks.27', 'temporal_02'),
            list of ints/names, or None = all layers.
    mode  : 'ordered' | 'static' | 'terminal' | 'shuffle' | 'reverse' (what the dataset was extracted with,
            see protocol(...)['modes']); a combined key like 'ordered_delta' is also accepted (pool ignored).
    pool  : 'target' (target-mask pooled) | 'global' (all tokens) | 'delta' (late-half minus early-half target).
            Use feature_key(task, mode) for the old readout convention (direction -> delta, others -> target).
    sample_ids / task : subset (order of sample_ids is kept; otherwise canonical samples() order).
    Returns (X, ids): X (N, D) for a single layer, (N, L', D) otherwise; ids = list of sample_id.
    Checks: protocol_sha, sample_id, video_sha against samples(); strict=True raises on missing files.
    """
    if '_' in mode:
        mode, pool = mode.split('_', 1)
    assert pool in POOLS, pool
    proto = protocol(dataset, ckpt, root)
    if mode not in proto['modes']:
        raise KeyError(f'{dataset}/{ckpt} has modes {proto["modes"]}, not {mode!r}')
    import hashlib
    psha = hashlib.sha256(json.dumps(proto, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    names = list(proto['layers'])
    li = layer
    if isinstance(layer, (list, tuple)):
        li = [_layer_index(x, names) for x in layer]
    else:
        li = _layer_index(layer, names)
    rows = G.samples(dataset)
    by = {r['sample_id']: r for r in rows}
    if sample_ids is not None:
        rows = [by[s] for s in sample_ids]
    if task is not None:
        rows = [r for r in rows if r['task'] == task]
    d = _dir(dataset, ckpt, root)
    key = f'{mode}_{pool}'
    out, ids = [], []
    for r in rows:
        p = d / f"{r['file_id']}.npz"
        if not p.exists():
            if strict:
                raise FileNotFoundError(p)
            continue
        with np.load(p, allow_pickle=False) as z:
            assert str(z['protocol_sha']) == psha, f'{p}: protocol_sha mismatch'
            assert str(z['sample_id']) == r['sample_id'], p
            a = z[key]
            out.append(a if li is None else a[li])
        ids.append(r['sample_id'])
    if not out:
        return np.zeros((0,), dtype), ids
    X = np.stack(out).astype(dtype, copy=False)
    assert np.isfinite(X).all()
    return X, ids
