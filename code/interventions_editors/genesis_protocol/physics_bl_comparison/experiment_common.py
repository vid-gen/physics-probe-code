"""Independent experiment root: old videos and features are read-only; new features, readouts and audits are stored separately."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '2'
import hashlib, importlib.util, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'physics_clearcontrast_20260918'
FRESH = ROOT.parent / 'physics_direction_freshholdout_20260918'
DATA = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_bl_comparison_20260922')
GEN = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/genesis_physics_probe_20260828')
OLD_DATA = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_clearcontrast_20260918')
FRESH_DATA = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_direction_freshholdout_20260918')
CORE = ROOT.parent / 'genesis_physics_probe_20260828/scripts/experiment_20260910_native.py'
SEEDS = [91801, 91802, 91803]
MODELS = {'B': (12,768,'vit_base'), 'L': (24,1024,'vit_large')}
sys.path.insert(0, str(SOURCE))
import readouts as R
import probe_math as M
from feature_integrity import verified_video

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(8<<20), b''): h.update(part)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def load_module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def checkpoint(model):
    return GEN / 'models' / ('vjepa2_1_vitb_dist_vitG_384.pt' if model=='B' else 'vjepa2_1_vitl_dist_vitG_384.pt')
def records(): return read(ROOT/'manifest.json')
def task_rows(task,seed):
    rows=[r.copy() for r in records() if r['task']==task]
    if task=='direction':
        pass
    R.split_masks(rows,seed)
    return rows
def feature_path(row,model):
    return DATA/'features_B'/(row['episode_id']+'.npz') if model=='B' else Path(row['l_feature'])
def array(rows,model,key):
    import numpy as np
    expected=MODELS[model][:2];values=[]
    protocol_sha=sha(ROOT/'results/feature_protocol_B.json') if model=='B' else None
    for row in rows:
        with np.load(feature_path(row,model),allow_pickle=False) as d:
            assert str(d['episode_id'])==row['episode_id']
            assert int(d['prefix_frames'])==row['prefix_frames']
            assert str(d['protocol_sha'])==(protocol_sha or row['l_protocol_sha'])
            v=d[key];assert v.shape==expected and np.isfinite(v).all()
            values.append(v)
    return np.stack(values).astype('float64')
def result_dir(model,task,seed,mode='ordered'):
    return ROOT/'results/readouts'/model/f'{task}_{seed}_pca16_{R.feature_key(task,mode)}'
def state(stage,**kw):dump(ROOT/'job_state.json',dict(status='running',stage=stage,updated_unix=time.time(),**kw))
