"""an earlier pipeline stage: labels of the 840 new-shape videos for the two input windows (same rule as temporal_controls/labels/make_labels_window.py):
  w32 : c = 32 (frames 0..31, observation end = frame 31)  -> DINOv3-L, V-JEPA2.1-L, Qwen3-VL-8B vision tower, VGGT-1B
  w33 : c = 33 (frames 0..32, observation end = frame 32)  -> LTX-2.5, Cosmos (= the package manifests' labels)
Formula = labels_formula.labels() of the new-shape package (verbatim main-set labels.py formulas).
Self-check: with c = manifest prefix (33) every numeric manifest label is reproduced (rel 1e-6).
Writes T4/results/genesis_new_shapes/labels/labels_shape_w{32,33}.csv + w32_vs_w33.txt
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ['Q_DATASET'] = 'shape'
os.environ['Q_WIN'] = 'w33'
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/new_shapes/extract'))
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'genesis_new_shapes_pack/03_code_and_protocol'))
import qstore
from labels_formula import labels

OUT = qstore.T4 / 'results/genesis_new_shapes/labels'
HEAD = ['episode_id', 'task', 'shape', 'group', 'condition_id', 'split_91801', 'split_91802', 'split_91803', 'window_frames']
KEYS = ['mass_log10', 'friction', 'mu', 'speed_mean', 'vx', 'vy', 'vz', 'terminal_speed', 'position_x', 'position_y', 'end_x', 'end_y',
        'future_displacement', 'observation_seconds']


def main():
    rows = qstore.shape_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in rows:
        st = dict(np.load(Path(r['video_path']).parent / 'states.npz'))
        o = labels(dict(r, prefix_frames=33), st)
        for k in KEYS:
            assert abs(float(o[k]) - float(r[k])) <= 1e-6 * max(1, abs(float(r[k]))), (r['episode_id'], k)
        n += 1
    rec = {}
    for c in (32, 33):
        rec[c] = []
        for r in rows:
            st = dict(np.load(Path(r['video_path']).parent / 'states.npz'))
            o = labels(dict(r, prefix_frames=c), st)
            rec[c].append(dict({k: r.get(k) for k in HEAD if k != 'window_frames'}, window_frames=c, **{k: o[k] for k in KEYS}))
        with (OUT / f'labels_shape_w{c}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=HEAD + KEYS)
            w.writeheader()
            w.writerows(rec[c])
    lines = [f'self-check: manifest labels reproduced with c=33 for {n} rows', 'w32 vs w33 per task/shape: max|diff|, std(w33), r']
    for task in ('mass', 'friction', 'kinematics'):
        for shape in ('box', 'cylinder'):
            ii = [i for i, r in enumerate(rows) if r['task'] == task and r['shape'] == shape]
            for k in ('speed_mean', 'vx', 'vy', 'mass_log10', 'friction'):
                a = np.array([rec[32][i][k] for i in ii], float)
                b = np.array([rec[33][i][k] for i in ii], float)
                d = float(np.abs(a - b).max())
                if d > 1e-9:
                    lines.append(f'{task:10s} {shape:8s} {k:12s} {d:10.4g} {b.std():10.4g} {np.corrcoef(a, b)[0, 1]:.6f}')
    (OUT / 'w32_vs_w33.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
