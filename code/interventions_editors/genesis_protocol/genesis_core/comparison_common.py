"""Three-model equal-input comparison. Old data, weights and results are read-only; new outputs go only to this run's folder."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '2'
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
PARENT = WORK / 'physics_bl_comparison_20260922'
CAMERA = WORK / 'physics_camera_20260923'
DATA = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_allmodels_32x384_20260923/genesis_core')
PREVIOUS_DATA = Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_videomaev2_20260923')
sys.path.insert(0, str(PARENT))
import experiment_common as C
import numpy as np
read, dump, sha, load_module = C.read, C.dump, C.sha, C.load_module
R, M, SEEDS = C.R, C.M, C.SEEDS
MODELS = {'VideoMAEv2-B': (12, 768), 'VJEPA-B': (12, 768), 'VJEPA-L': (24, 1024)}
VIEWS = ['original', 'yaw35', 'elev15']
FRAMES, SIZE = 32, 384
TEMPORAL, SPATIAL = FRAMES//2, (SIZE//16)**2
TOKENS = TEMPORAL * SPATIAL
REPO = PREVIOUS_DATA / 'third_party/VideoMAEv2'
WEIGHT = PREVIOUS_DATA / 'models/distill/vit_b_k710_dl_from_giant.pth'

def checkpoint(model):
    return WEIGHT if model == 'VideoMAEv2-B' else C.checkpoint(model[-1])

def records(): return read(ROOT / 'manifest.json')
def camera_records(): return read(ROOT / 'camera_manifest.json')
def task_rows(task, seed):
    rows = [r.copy() for r in records() if r['task'] == task]
    R.split_masks(rows, seed)
    return rows

def video_path(row, view='original'):
    if view == 'original': return Path(row['episode_dir']) / 'video.npz'
    return Path(os.environ.get('DATA_ROOT', 'data'), 'original_runs/physics_camera_20260923/episodes') / view / row['episode_id'] / 'video.npz'

def feature_path(row, model, view='original'):
    return DATA / 'features' / model / view / (row['episode_id'] + '.npz')

def result_dir(model, task, seed, mode='ordered'):
    return ROOT / 'results/readouts' / model / f'{task}_{seed}_pca16_{R.feature_key(task, mode)}'

def state(stage, **kw):
    dump(ROOT / 'job_state.json', dict(status='running', stage=stage, updated_unix=time.time(), **kw))

def check_protocol():
    p = read(ROOT / 'protocol.json')
    return p

def array(rows, model, key, view='original'):
    protocol_sha = sha(ROOT / 'results' / f'feature_protocol_{model}.json')
    values = []
    for row in rows:
        with np.load(feature_path(row, model, view), allow_pickle=False) as d:
            assert str(d['episode_id']) == row['episode_id'] and str(d['view']) == view
            assert int(d['prefix_frames']) == row['prefix_frames']
            assert str(d['protocol_sha']) == protocol_sha
            if view == 'original': pass
            else: pass
            v = d[key]
            assert v.shape == MODELS[model] and np.isfinite(v).all()
            values.append(v)
    return np.array(values, dtype='float64')
