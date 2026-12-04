"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import time
from pathlib import Path, PurePath

import numpy as np

from .data import CODE, PKG, SEEDS, load_manifest
from .store import RESULT_ROOT, dump_json, feature_key, parse_axis

SOURCE = CODE / 'high_contrast_motion'
PARENT = CODE / 'base_large_comparison'
CORE = CODE / 'motion_encoders_32x384/genesis_core'
TEMPORAL = CODE / 'motion_encoders_32x384/temporal_capacity'
QWEN = CODE / 'qwen3vl_motion'
LEACE_SPECS_USED = ('mass', 'rotation')


class _Forbidden:
    """(Original non-English docstring omitted in the public release.)"""

    def __init__(self, name):
        self._name = name

    def __truediv__(self, other):
        raise RuntimeError(f'access to original path constant forbidden: {self._name} / {other}')

    def __fspath__(self):
        raise RuntimeError(f'access to original path constant forbidden: {self._name}')

    @property
    def parent(self):
        raise RuntimeError(f'access to original path constant forbidden: {self._name}.parent')

    def __repr__(self):
        return f'<forbidden {self._name}>'


class _Route:
    """(Original non-English docstring omitted in the public release.)"""

    def __init__(self, routes: dict, name: str):
        self._routes, self._name = routes, name

    def __truediv__(self, key):
        if key not in self._routes:
            raise RuntimeError(f'{self._name}: unregistered path {key}')
        return self._routes[key]

    def __repr__(self):
        return f'<route {self._name}>'


class _Collapse:
    """(Original non-English docstring omitted in the public release.)"""

    def __init__(self, target: Path, expected: str):
        self._target, self._expected = Path(target), expected

    def __truediv__(self, name):
        assert name == self._expected, (name, self._expected)
        return self._target


_NS = None


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _extract_function(path: Path, name: str, lineno: int, namespace: dict):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert fn.lineno == lineno, (path, name, fn.lineno)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def _is_foreign(p) -> bool:
    if not isinstance(p, PurePath):
        return False
    roots = [PKG,]
    roots.extend(Path(os.environ[name]) for name in ('DATA_ROOT', 'OUTPUT_ROOT') if os.environ.get(name))
    return any(p == root or root in p.parents for root in roots)


def pkg():
    """(Original non-English docstring omitted in the public release.)"""
    global _NS
    if _NS is not None:
        return _NS
    sys.dont_write_bytecode = True
    added = [str(p) for p in (SOURCE, PARENT, CORE, TEMPORAL)]
    for p in reversed(added):
        sys.path.insert(0, p)
    try:
        for clash in ('common', 'readouts', 'probe_math', 'feature_integrity', 'experiment_common',
                      'comparison_common', 'b_common', 'mlp_math', 'mlp_readouts'):
            assert clash not in sys.modules, f'module name clash: {clash} already imported'
        import readouts as R
        import probe_math as M
        import b_common as B
        import mlp_readouts as MLP
        import mlp_math as N
        I = _load('genesis_er_interventions', PARENT / 'interventions.py')
    finally:
        for p in added:
            while p in sys.path:
                sys.path.remove(p)
    G, C = B.G, B.G.C
    from scipy.special import expit
    prediction = _extract_function(QWEN / 'run_temporal.py', 'prediction', 7, {'np': np, 'expit': expit})
    mods = [R, M, B, MLP, N, I, G, C, sys.modules['common']]
    for m in mods:
        for k, v in list(vars(m).items()):
            if _is_foreign(v):
                setattr(m, k, _Forbidden(f'{m.__name__}.{k}'))
    state_file = RESULT_ROOT / '_state' / 'job_state.json'

    def state(stage, **kw):
        dump_json(state_file, dict(status='running', stage=stage, updated_unix=time.time(), **kw))
    for m in (B, MLP, G, C, I):
        if hasattr(m, 'state'):
            m.state = state
    for m in (B, G, C, I):
        if hasattr(m, 'check_protocol'):
            m.check_protocol = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('the original check_protocol depends on original-machine paths; calling it is forbidden'))
    M.np = _NumpySvdFallback()
    _NS = dict(R=R, M=M, B=B, G=G, C=C, MLP=MLP, N=N, I=I, prediction=prediction, state_file=state_file)
    return _NS


class _LinalgSvdFallback:
    """(Original non-English docstring omitted in the public release.)"""

    def __getattr__(self, name):
        return getattr(np.linalg, name)

    @staticmethod
    def svd(a, *args, **kwargs):
        try:
            return np.linalg.svd(a, *args, **kwargs)
        except np.linalg.LinAlgError as exc:
            import scipy.linalg as sl
            from .store import LOG_DIR
            fm = kwargs.get('full_matrices', args[0] if args else True)
            out = sl.svd(np.asarray(a), full_matrices=fm, lapack_driver='gesvd')
            ctx = {}
            import inspect
            for fr in inspect.stack()[1:12]:
                for k in ('task', 'seed', 'mode', 'layer', 'target'):
                    if k not in ctx and k in fr.frame.f_locals and isinstance(fr.frame.f_locals[k], (str, int, np.integer)):
                        ctx[k] = int(fr.frame.f_locals[k]) if isinstance(fr.frame.f_locals[k], np.integer) else fr.frame.f_locals[k]
                ctx.setdefault('caller', []).append(f'{Path(fr.filename).name}:{fr.function}')
            if 'layer' in ctx and isinstance(ctx['layer'], int):
                ctx['pseudo_layer_1based'] = ctx['layer'] + 1
            with open(LOG_DIR / 'stage_R_svd_fallback.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(t=time.strftime('%m-%d %H:%M:%S'), shape=list(np.shape(a)), error=str(exc),
                                         argv=sys.argv[1:], driver='gesvd', **ctx), ensure_ascii=False, default=str) + '\n')
            return out


class _NumpySvdFallback:
    """(Original non-English docstring omitted in the public release.)"""
    linalg = _LinalgSvdFallback()

    def __getattr__(self, name):
        return getattr(np, name)



def result_root(model: str) -> Path:
    return RESULT_ROOT / model


def run_dir(model: str, task: str, seed: int, key: str, subdir: str = 'readouts') -> Path:
    """(Original non-English docstring omitted in the public release.)"""
    return RESULT_ROOT / model / subdir / f'{task}_{seed}_pca16_{key}'


def _write_axis(folder: Path, axis):
    if axis is None:
        return
    rec = dict(feature_axis=list(axis), table=[dict(layer=i + 1, name=n, sigma=parse_axis(n)[0], block=parse_axis(n)[1])
                                               for i, n in enumerate(axis)])
    path = folder / 'feature_axis.json'
    if path.exists():
        assert json.loads(path.read_text())['feature_axis'] == list(axis), f'{path}: pseudo-layer axis differs from existing results'
    else:
        dump_json(path, rec)


def _read_axis(folder: Path):
    p = folder / 'feature_axis.json'
    return json.loads(p.read_text())['feature_axis'] if p.exists() else None


def task_rows(task: str, seed: int | None = None) -> list[dict]:
    """(Original non-English docstring omitted in the public release.)"""
    rows = load_manifest(task)
    if seed is not None:
        pkg()['R'].split_masks(rows, seed)
    return rows


def _key(task, mode):
    return mode if '_' in mode else feature_key(task, mode)



def run_readout(model: str, task: str, x: np.ndarray, mode: str = 'ordered', *, axis=None, seeds=SEEDS,
                subdir: str = 'readouts', repetitions: int = 1000):
    """(Original non-English docstring omitted in the public release.)"""
    ns = pkg()
    rows = task_rows(task)
    x = np.asarray(x, dtype='float64')
    assert x.ndim == 3 and x.shape[0] == len(rows), x.shape
    if axis is not None:
        assert len(axis) == x.shape[1], (len(axis), x.shape)
    key = _key(task, mode)
    out = {}
    for seed in seeds:
        res = ns['R'].run_feature(rows, x, task, seed, 'pca16', key, repetitions=repetitions,
                                  output_root=RESULT_ROOT / model / subdir)
        _write_axis(run_dir(model, task, seed, key, subdir), axis)
        out[seed] = res
    return out



def run_temporal(model: str, task: str, mode: str, x: np.ndarray, *, axis=None, seeds=SEEDS,
                 normal_subdir: str = 'readouts', repetitions: int = 1000):
    """(Original non-English docstring omitted in the public release.)"""
    assert mode in ('shuffle', 'reverse')
    ns = pkg()
    R, B, pred = ns['R'], ns['B'], ns['prediction']
    rows = task_rows(task)
    x = np.asarray(x, dtype='float64')
    groups = np.array([str(r['group']) for r in rows])
    key = feature_key(task, mode)
    results = []
    for seed in seeds:
        _, _, te = R.split_masks(rows, seed)
        normal = run_dir(model, task, seed, feature_key(task, 'ordered'), normal_subdir)
        assert (normal / 'summary.json').exists(), f'missing normal readout {normal}'
        if axis is not None and _read_axis(normal) is not None:
            assert _read_axis(normal) == list(axis), 'perturbed features and the normal readout have different pseudo-layer axes; fixed heads unusable'
        rr = R.run_feature(rows, x, task, seed, 'pca16', key, output_root=RESULT_ROOT / model / 'temporal_retrained',
                           repetitions=repetitions)
        _write_axis(run_dir(model, task, seed, key, 'temporal_retrained'), axis)
        retrained = {s['target']: s for s in rr}
        for target in R.TARGETS[task]:
            folder = normal / target
            s = json.loads((folder / 'summary.json').read_text())
            out = RESULT_ROOT / model / 'temporal_fixed' / f'{task}_{seed}_{mode}' / target
            if (out / 'summary.json').exists():
                results.append(json.loads((out / 'summary.json').read_text()))
                continue
            out.mkdir(parents=True, exist_ok=True)
            if s['status'] != 'complete':
                result = dict(model=model, task=task, target=target, seed=seed, mode=mode, status=s['status'], reason=s.get('reason'))
                dump_json(out / 'summary.json', result)
                results.append(result)
                continue
            with np.load(folder / 'locked_head.npz') as d:
                h = {k: d[k] for k in d.files}
            with np.load(folder / 'predictions.npz') as d:
                old = {k: d[k] for k in d.files}
            assert np.array_equal(old['episode_id'], [r['episode_id'] for r in rows])
            assert np.array_equal(old['split'] == 'test', te)
            y = R.y_for(rows, target)
            assert np.array_equal(y, old['truth'])
            p = pred(x[:, s['setting']['layer'] - 1], h)
            B.save_predictions(out / 'predictions.npz', rows, seed, y, p, old['constant'])
            rf = run_dir(model, task, seed, key, 'temporal_retrained') / target
            with np.load(rf / 'predictions.npz') as d:
                assert np.array_equal(d['episode_id'], old['episode_id'])
                rp = d['prediction'].copy()
            result = dict(model=model, task=task, target=target, seed=seed, mode=mode, status='complete',
                          fixed_metrics=R.metric(y[te], p[te], target, groups[te]),
                          normal_metrics=s['metrics'], retrained_metrics=retrained[target]['metrics'],
                          fixed_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], p[te], groups[te], target, seed),
                          retrained_minus_normal_ci=B.paired_ci(y[te], old['prediction'][te], rp[te], groups[te], target, seed),
                          fixed_head_sha=s['head_sha'], fixed_layer=s['setting']['layer'],
                          retrained_setting=retrained[target].get('setting'),
                          test_groups=len(np.unique(groups[te])), normal_dir=str(normal))
            dump_json(out / 'summary.json', result)
            results.append(result)
    return results



def run_mlp(model: str, task: str, x: np.ndarray, *, seeds=SEEDS, normal_subdir: str = 'readouts', axis=None):
    """(Original non-English docstring omitted in the public release.)"""
    ns = pkg()
    MLP, G = ns['MLP'], ns['G']
    rows = task_rows(task)
    x = np.asarray(x, dtype='float64')
    MLP.ROOT = _Route({'results/mlp': _Collapse(RESULT_ROOT / model / 'mlp', model), 'job_state.json': ns['state_file']},
                      'mlp_readouts.ROOT')
    G.result_dir = lambda m, t, s, mode='ordered': run_dir(model, t, s, feature_key(t, mode), normal_subdir)
    out = {}
    for seed in seeds:
        out[seed] = MLP.run(rows, x, model, task, seed)
        if axis is not None:
            _write_axis(RESULT_ROOT / model / 'mlp' / f'{task}_{seed}', axis)
    return out



def run_leace(model: str, task: str, x_ordered_target: np.ndarray, *, seeds=SEEDS, normal_subdir: str = 'readouts'):
    """(Original non-English docstring omitted in the public release.)"""
    assert task in LEACE_SPECS_USED
    ns = pkg()
    I, R = ns['I'], ns['R']
    spec = next(s for s in I.SPECS if s[0] == task)
    x = np.asarray(x_ordered_target, dtype='float64')
    I.ROOT = _Route({'results/interventions': _Collapse(RESULT_ROOT / model / 'leace', model)}, 'interventions.ROOT')
    I.task_rows = lambda t, s: task_rows(t, s)

    def array(rows, m, key):
        assert m == model and key == 'ordered_target'
        assert [r['episode_id'] for r in rows] == [r['episode_id'] for r in task_rows(task)]
        return x
    I.array = array
    I.result_dir = lambda m, t, s, mode='ordered': run_dir(model, t, s, R.feature_key(t, mode), normal_subdir)
    return {seed: I.run_one(model, *spec, seed) for seed in seeds}
