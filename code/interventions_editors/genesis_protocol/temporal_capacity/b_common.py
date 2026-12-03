"""Shared functions of the temporal-capacity stage. The earlier stage is read-only; new caches, readouts and logs are written separately."""
import sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'genesis_core'))
import comparison_common as G
np, R, M = G.np, G.R, G.M
read, dump, sha = G.read, G.dump, G.sha
MODELS, SEEDS = G.MODELS, G.SEEDS
DATA = G.DATA.parent/'temporal_capacity'
MODES = ['shuffle', 'reverse']
FRACTIONS = [.1, .25, .5, 1.]
BLOCK_PERM = np.random.default_rng(92321).permutation(16)

def state(stage, **kw):
    dump(ROOT/'job_state.json', dict(status='running', stage=stage, updated_unix=G.time.time(), **kw))

def indices(length, mode):
    """Sample uniformly first, then shuffle; never reorder the source video and then sample frames uniformly."""
    original = np.rint(np.linspace(0, length-1, 32)).astype('int64')
    if mode == 'shuffle': return original.reshape(16, 2)[BLOCK_PERM].reshape(32)
    if mode == 'reverse': return original[::-1].copy()
    if mode == 'ordered': return original
    raise ValueError(mode)

def grouped_subsets(rows, seed):
    tr, va, te = R.split_masks(rows, seed)
    groups = np.array([str(r['group']) for r in rows])
    ordered = np.random.default_rng(seed+923).permutation(np.unique(groups[tr])).tolist()
    return {str(f): ordered[:min(len(ordered), max(2, int(np.ceil(f*len(ordered)))))] for f in FRACTIONS}

def check_protocol():
    core = G.check_protocol()
    p = read(ROOT/'protocol.json')
    assert p['core_protocol_sha'] in {sha(G.ROOT/'protocol.json'), core.get('archive_protocol_sha')}
    return p

def feature_path(row, model): return DATA/'features'/model/(row['episode_id']+'.npz')

def array(rows, model, mode):
    pool = 'delta' if rows[0]['task']=='direction' else 'target'
    protocol = ROOT/'protocol.json'
    fingerprints = {sha(protocol), read(protocol).get('archive_protocol_sha')}
    values=[]
    for row in rows:
        with np.load(feature_path(row,model),allow_pickle=False) as d:
            assert str(d['episode_id']) == row['episode_id']
            assert str(d['protocol_sha']) in fingerprints
            assert np.array_equal(d[mode+'_source_indices'],indices(row['prefix_frames'],mode))
            v=d[mode+'_'+pool]; assert v.shape==MODELS[model] and np.isfinite(v).all()
            values.append(v)
    return np.asarray(values,dtype='float64')

def primary(y, p, target):
    if target=='future_contact': return float(R.roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    if target=='direction': return float(M.angular_errors(y,p).mean())
    return M.r2(y,p)

def paired_ci(y, original, changed, groups, target, seed):
    """Report changed - original; positive R^2/AUROC means improvement, positive angular error means worse."""
    units=[np.flatnonzero(groups==u) for u in np.unique(groups)]
    rng=np.random.default_rng(seed); values=[]
    for _ in range(1000):
        ix=np.concatenate([units[j] for j in rng.integers(len(units),size=len(units))])
        a,b=primary(y[ix],original[ix],target),primary(y[ix],changed[ix],target)
        if a is not None and b is not None and np.isfinite([a,b]).all(): values.append(b-a)
    return dict(interval95=np.quantile(values,[.025,.975]).tolist() if values else None,
                resampling_unit='base_condition_group', valid=len(values), groups=len(units))

def save_predictions(path, rows, seed, y, prediction, constant):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,truth=y,prediction=prediction,constant=constant,
        episode_id=np.array([r['episode_id'] for r in rows]),
        trajectory_id=np.array([r['trajectory_id'] for r in rows]),
        group=np.array([str(r['group']) for r in rows]),
        split=np.array([R.split_value(r,seed) for r in rows]))
