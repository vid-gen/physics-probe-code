"""Level-3 replay: re-extract DINOv3-L features for a few synthetic-material videos with the released extractor,
apply the released readout heads, and compare with the released per-sample predictions.

Uses the released per-frame extractor (temporal_controls/extract/perframe.py: episode(), i.e. target-mask pooled
features of every block for frames 0..32), forms the observation-condition feature exactly as the readout loader does
(mean of the per-frame features over the condition's frame indices, float64), and applies
  - the Fixed heads (normal condition)  -> conditions normal, static (first frame), terminal (last frame)
  - the Refit heads of static / terminal
with the released material_readout/readout/m_cls.predict. Compared quantities: predicted class (must be identical)
and the max absolute difference of the scores (logits / ridge scores).
Usage:
  DATA_ROOT=<release>/code/observation_controls/project MASS_PROBE_ROOT=<root containing cache/hf/...> \
  python replay_level3_material.py --videos <genesis_material_pack>/01_data --n 12 --device cuda:0
"""
import argparse, csv, gzip, json, os, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--release-root', default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
ap.add_argument('--videos', required=True, help='<genesis_material_pack>/01_data (per-set folders orig/yaw35/elev15/box/cylinder)')
ap.add_argument('--n', type=int, default=12)
ap.add_argument('--seed', default='91801')
ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
REL = a.release_root
PROJ = os.path.join(REL, 'code', 'observation_controls', 'project')
os.environ.setdefault('DATA_ROOT', PROJ)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(PROJ, 'paper_runs_20261108_night', 'temporal_controls', 'extract'))
sys.path.insert(0, os.path.join(PROJ, 'paper_runs_20261109_genesis_material', 'material_readout', 'readout'))
import perframe as PFR
import m_cls
MODEL = 'dinov3_vitl16'
labels = list(csv.DictReader(open(os.path.join(REL, 'manifests', 'observation_controls', 'genesis_material_labels.csv'))))
rows = [r for r in labels if r['set'] == 'orig' and r['splits.' + a.seed] == 'test'][:a.n]
PFR.D.episode_dir = lambda row: Path(a.videos) / 'orig' / row['episode_id']
spec, ext = PFR.C.build(MODEL, a.device)
feats = {}
for r in rows:
    tgt, _ = PFR.episode(ext, spec, dict(episode_id=r['episode_id']))
    feats[r['episode_id']] = tgt
COND_IDX = {'normal': list(range(32)), 'static': [0] * 32, 'terminal': [31] * 32}
pred = {}
with gzip.open(os.path.join(REL, 'predictions', 'observation_controls', 'genesis_material_predictions.csv.gz'), 'rt') as f:
    for r in csv.DictReader(f):
        if r['model'] == MODEL and r['split_seed'] == a.seed and r['condition'] in COND_IDX and r['episode_id'] in feats:
            pred[(r['condition'], r['setting'], r['readout'], r['episode_id'])] = (int(r['predicted_class']), np.array([float(r[f'score_{k}']) for k in range(6)]))
H = os.path.join(REL, 'readouts', 'observation_controls', 'genesis_material')
out = []
for cond, idx in COND_IDX.items():
    X = np.stack([feats[r['episode_id']][idx].astype(np.float64).mean(0) for r in rows])
    for setting in (['original'] if cond == 'normal' else ['fixed', 'refit']):
        for ro in ('mlp', 'ridge'):
            hp = os.path.join(H, 'fixed' if setting in ('original', 'fixed') else f'refit/{cond}', MODEL, f'{ro}_seed{a.seed}.npz')
            dev = 'cpu' if a.device == 'cpu' else None
            s = m_cls.predict(hp, X, device=dev)
            ok = 0; err = 0.0
            for i, r in enumerate(rows):
                pc, ps = pred[(cond, setting, ro, r['episode_id'])]
                ok += int(int(np.argmax(s[i])) == pc); err = max(err, float(np.abs(s[i] - ps).max()))
            out.append(dict(condition=cond, setting=setting, readout=ro, n=len(rows), same_class=ok, max_abs_score_diff=err))
            print(out[-1], flush=True)
json.dump(dict(model=MODEL, device=a.device, seed=a.seed, episodes=[r['episode_id'] for r in rows], results=out),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'replay_level3_material.json'), 'w'), indent=1)
