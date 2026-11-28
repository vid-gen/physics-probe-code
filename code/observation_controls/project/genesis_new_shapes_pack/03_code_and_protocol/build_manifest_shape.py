"""Manifest + labels for the new-shape set (after generate_shape.py).
Labels = labels() of Genesis_P1-4去相关补充包_20261106/03_code_and_protocol/build_manifest.py (= main-set labels.py:one formulas, frame
c-1 = observation end, plus end_x/end_y/terminal_speed ...), imported read-only from a copy kept next to this file
(labels_formula.py).  Also audits every episode: completeness, tilt (upright check), border margin, mask pixels.
usage: python build_manifest_shape.py --plan plan_shape.json --pkg <package dir>
writes <pkg>/02_labels_and_splits/{manifest_shape.json, labels_shape.csv, splits.csv} and <pkg>/04_index_and_audit/audit.json
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from labels_formula import labels


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--pkg', required=True)
    a = ap.parse_args()
    pkg = Path(a.pkg)
    plan = json.loads(Path(a.plan).read_text())
    rows, audit, missing = [], defaultdict(list), []
    for r in plan:
        d = pkg / '01_data' / r['task'] / r['episode_id']
        if not (d / 'episode_complete.json').exists():
            missing.append(r['episode_id'])
            continue
        st = dict(np.load(d / 'states.npz'))
        ec = json.loads((d / 'episode_complete.json').read_text())
        ph = json.loads((d / 'physics_complete.json').read_text())
        row = dict(r, camera_id='camera_a', color='blue', video_sha=ec['video_sha'])
        row.update(labels(r, st))
        rows.append(row)
        k = f"{r['task']}/{r['shape']}"
        audit[k].append(dict(tilt=ph['max_tilt_deg'], omega=ph['max_abs_omega'], margin=ec['min_border_margin'],
                             mask=ec['min_mask_pixels'], mass=ph['measured_mass']))
    assert not missing, f'{len(missing)} episodes missing, e.g. {missing[:3]}'
    out = pkg / '02_labels_and_splits'
    out.mkdir(parents=True, exist_ok=True)
    cols = ['episode_id', 'task', 'shape', 'group', 'branch', 'condition_id', 'trajectory_id', 'split_91801', 'split_91802', 'split_91803',
            'mu', 'speed', 'direction', 'speed_mean', 'vx', 'vy', 'vz', 'terminal_speed', 'future_displacement', 'end_x', 'end_y']
    with (out / 'labels_shape.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for k, v in audit.items():
        summ[k] = dict(n=len(v), max_tilt_deg=max(x['tilt'] for x in v), max_abs_omega=max(x['omega'] for x in v),
                       min_border_margin=min(x['margin'] for x in v), min_mask_pixels=min(x['mask'] for x in v),
                       mass=sorted({round(x['mass'], 6) for x in v}))
    sp = {}
    for task in ('friction', 'kinematics'):
        for shape in ('box', 'cylinder'):
            rr = [r for r in rows if r['task'] == task and r['shape'] == shape]
            sp[f'{task}/{shape}'] = {s: dict(Counter(r[f'split_{s}'] for r in rr)) for s in (91801, 91802, 91803)}
            for t in ('speed_mean', 'friction', 'vx', 'vy'):
                y = np.array([r[t] for r in rr])
                summ[f'{task}/{shape}'][f'{t}_range'] = [float(y.min()), float(y.max())]
    pa = pkg / '04_index_and_audit'
    pa.mkdir(parents=True, exist_ok=True)
    tmp = out / 'manifest_shape.json.tmp'
    tmp.write_text(json.dumps(rows, indent=0))
    tmp.replace(out / 'manifest_shape.json')
    (pa / 'audit.json').write_text(json.dumps(dict(n=len(rows), per_set=summ, split_videos=sp), indent=1))
    print(json.dumps(dict(n=len(rows), per_set=summ, split_videos=sp), indent=1))


if __name__ == '__main__':
    main()
