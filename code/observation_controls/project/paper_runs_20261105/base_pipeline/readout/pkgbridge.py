"""Load the original readout code (read-only) and route its outputs to E-G2's own result root.

Copied/adapted from CO/src/mass_probe/genesis/readout_bridge.py (not imported, so its hard-coded GP result root is never
touched).  Original files (PKG = genesis_controlled_pack/03_code_and_protocol, SUPC = 补充包/03_code_and_protocol):
  R  = PKG/physics_clearcontrast_20260918/readouts.py        (TARGETS, run_feature, split_masks, y_for, metric, bootstrap, ...)
  M  = PKG/physics_clearcontrast_20260918/probe_math.py      (Representation, decomposition, fit_decomposed, r2, ...)
  B  = PKG/physics_allmodels_32x384_20260923/temporal_capacity/b_common.py   (paired_ci, save_predictions, BLOCK_PERM)
  N  = .../temporal_capacity/mlp_math.py,  MLP = .../temporal_capacity/mlp_readouts.py (run)
  FM = SUPC/physics_allmodels_32x384_20260923/target_camera_adaptation/readout_runtime_v1/f_math.py
  FS = .../readout_runtime_v1/f_statistics.py
Every path constant that points at the original machines or at PKG is replaced by a _Forbidden placeholder.
"""
from __future__ import annotations

import os
import importlib.util
import json
import sys
import time
from pathlib import Path, PurePath

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
PKG = ROOT / 'genesis_controlled_pack'
SUP = ROOT / 'genesis_extension_pack'
CODE = PKG / '03_code_and_protocol'
SOURCE = CODE / 'physics_clearcontrast_20260918'
PARENT = CODE / 'physics_bl_comparison_20260922'
CORE = CODE / 'physics_allmodels_32x384_20260923/genesis_core'
TEMPORAL = CODE / 'physics_allmodels_32x384_20260923/temporal_capacity'
FDIR = SUP / '03_code_and_protocol/physics_allmodels_32x384_20260923/target_camera_adaptation/readout_runtime_v1'
SEED_PLAN = FDIR.parent / 'seed_identity_plan.draft.json'
HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / 'logs'
SEEDS = [91801, 91802, 91803]


class _Forbidden:
    def __init__(self, name):
        self._name = name

    def __truediv__(self, other):
        raise RuntimeError(f'forbidden original path constant {self._name} / {other}')

    def __fspath__(self):
        raise RuntimeError(f'forbidden original path constant {self._name}')

    @property
    def parent(self):
        raise RuntimeError(f'forbidden original path constant {self._name}.parent')

    def __repr__(self):
        return f'<forbidden {self._name}>'


class Route:
    """Only listed sub-paths are allowed."""

    def __init__(self, routes: dict, name: str):
        self._routes, self._name = routes, name

    def __truediv__(self, key):
        if key not in self._routes:
            raise RuntimeError(f'{self._name}: unregistered path {key}')
        return self._routes[key]


class Collapse:
    """ROOT/'results/mlp'/<model> -> local dir (model name checked)."""

    def __init__(self, target: Path, expected: str):
        self._target, self._expected = Path(target), expected

    def __truediv__(self, name):
        assert name == self._expected, (name, self._expected)
        return self._target


def _is_foreign(p) -> bool:
    if not isinstance(p, PurePath):
        return False
    s = str(p)
    return s.startswith('/original_workdir') or s.startswith('/home/<original_author>') or s.startswith(str(PKG)) or s.startswith(str(SUP))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


class _LinalgSvdFallback:
    """np.linalg proxy for probe_math: gesdd first (bit-identical to the original); only on LinAlgError fall back to
    scipy gesvd and log the event (same deviation as CO readout_bridge, 2026-10-13)."""

    def __getattr__(self, name):
        return getattr(np.linalg, name)

    @staticmethod
    def svd(a, *args, **kwargs):
        try:
            return np.linalg.svd(a, *args, **kwargs)
        except np.linalg.LinAlgError as exc:
            import scipy.linalg as sl
            fm = kwargs.get('full_matrices', args[0] if args else True)
            out = sl.svd(np.asarray(a), full_matrices=fm, lapack_driver='gesvd')
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / 'svd_fallback.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(t=time.strftime('%m-%d %H:%M:%S'), shape=list(np.shape(a)), error=str(exc),
                                         argv=sys.argv[1:])) + '\n')
            return out


class _NumpySvdFallback:
    linalg = _LinalgSvdFallback()

    def __getattr__(self, name):
        return getattr(np, name)


_NS = None


def pkg():
    """Namespace dict: R, M, B, G, C, N, MLP, FM, FS, state_file. Loaded once per process."""
    global _NS
    if _NS is not None:
        return _NS
    sys.dont_write_bytecode = True
    added = [str(p) for p in (SOURCE, PARENT, CORE, TEMPORAL, FDIR)]
    for p in reversed(added):
        sys.path.insert(0, p)
    try:
        for clash in ('common', 'readouts', 'probe_math', 'feature_integrity', 'experiment_common', 'comparison_common',
                      'b_common', 'mlp_math', 'mlp_readouts', 'f_math', 'f_statistics'):
            assert clash not in sys.modules, f'module name clash: {clash}'
        import readouts as R
        import probe_math as M
        import b_common as B
        import mlp_readouts as MLP
        import mlp_math as N
        import f_math as FM
        import f_statistics as FS
    finally:
        for p in added:
            while p in sys.path:
                sys.path.remove(p)
    G, C = B.G, B.G.C
    for m in [R, M, B, MLP, N, G, C, sys.modules['common']]:
        for k, v in list(vars(m).items()):
            if _is_foreign(v):
                setattr(m, k, _Forbidden(f'{m.__name__}.{k}'))
    state_file = LOG_DIR / '_state' / f'job_state_{int(time.time() * 1e6)}_{id(R)}.json'

    def state(stage, **kw):
        C.dump(state_file, dict(status='running', stage=stage, updated_unix=time.time(), **kw))
    for m in (B, MLP, G, C):
        if hasattr(m, 'state'):
            m.state = state
    for m in (B, G, C):
        if hasattr(m, 'check_protocol'):
            m.check_protocol = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('original check_protocol disabled'))
    M.np = _NumpySvdFallback()
    _NS = dict(R=R, M=M, B=B, G=G, C=C, MLP=MLP, N=N, FM=FM, FS=FS, state_file=state_file)
    return _NS


def predict_head(x, h):
    """Fixed-head formula: genesis_core/evaluate_camera.py:predict == physics_qwen3vl_20261001/run_temporal.py:7-11."""
    from scipy.special import expit
    z = (x - h['pp_mean']) / h['pp_scale']
    if h['components'].size:
        z = z @ h['components'].T
    p = (z - h['mean']) @ h['weight'] + h['intercept']
    return expit(p).ravel() if str(h['head_kind']) == 'logistic' else p


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def seed_plan() -> dict:
    return read_json(SEED_PLAN)
