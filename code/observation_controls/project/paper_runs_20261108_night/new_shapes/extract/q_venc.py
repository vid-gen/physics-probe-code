"""an earlier pipeline stage: B's venc Genesis extractor (paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract/extract_genesis.py, imported
read-only) on Q's datasets, registered here as gdata datasets (same row fields as gdata._p14_rows):
  qshape : 840 new-shape videos (mass 200 + friction 256 + kinematics 384), window w32 -> frames 0..31
  qspins : 998 ABO turntable videos (frames 0..33 cached), window w32 -> frames 0..31
  qshapeold : the 640 friction/kinematics new-shape videos in the PREVIOUS window (prefix 33, rint(linspace(0,32,32)) = frames
              0..15,17..32) -- only for the anchor (reproduce the previous round's new-shape numbers)
encoder_source_indices = data.sample_indices(32) = 0..31; modes use data.source_indices(32, mode) (static = frame 0 x32,
terminal = frame 31 x32, shuffle = 16 two-frame blocks permuted by BLOCK_PERM) -- the same rule as P's main-set w32.
usage: python -B q_venc.py --ckpt vjepa21_vitl --dataset qshape --modes ordered --out-root T4/features/Q_shape/w32/venc
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DS = {'qshape': 'shape', 'qspins': 'spins', 'qshapeold': 'shape'}
_arg = sys.argv[sys.argv.index('--dataset') + 1]
assert _arg in DS, _arg
os.environ['Q_DATASET'] = DS[_arg]
os.environ['Q_WIN'] = 'w33' if _arg == 'qshapeold' else 'w32'
import qstore

EXT = os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract')
sys.path.insert(0, EXT)
import gdata as G

N = {'qshape': 840, 'qspins': 998, 'qshapeold': 640}


def _rows(dataset):
    out = []
    for r in qstore.load_manifest_Q():
        if dataset == 'qshapeold' and r['task'] == 'mass':
            continue
        c = int(r['prefix_frames'])
        assert c == (33 if dataset == 'qshapeold' else 32)
        out.append(dict(sample_id=r['episode_id'], file_id=r['episode_id'], dataset=dataset, task=r['task'], prefix_frames=c,
                        video_path=r['video_path'], video_sha=r['video_sha'], encoder_source_indices=G.D.sample_indices(c).tolist(),
                        group=str(r['group']), trajectory_id=r['trajectory_id'], splits={str(k): v for k, v in r['splits'].items()},
                        split=None, labels={k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                        extra=dict(view='original', shape=r.get('shape', 'spins')), raw=r))
    return out


G.DATASETS = tuple(G.DATASETS) + tuple(DS)
for d in DS:
    G.DEFAULT_MODES[d] = ['ordered']
    G.EXPECTED_COUNTS[d] = N[d]
_orig_samples = G.samples


def samples(dataset):
    if dataset not in DS:
        return _orig_samples(dataset)
    if dataset not in G._CACHE:
        rows = _rows(dataset)
        assert len(rows) == N[dataset] and len({r['file_id'] for r in rows}) == N[dataset]
        G._CACHE[dataset] = rows
    return [dict(r) for r in G._CACHE[dataset]]


G.samples = samples
import extract_genesis as E

assert E.G is G
if __name__ == '__main__':
    E.main()
