"""Manifest + labels + audit for the new-shape MASS batch (after generate_shape.py).
Labels = labels_formula.labels() (verbatim main-set formulas; observation end = frame prefix_frames-1 = 32).  The mass target is
mass_log10 (window independent).  Audit per episode: completeness/sha, tilt (body z vs world z), max |omega|, yaw drift,
border margin, mask pixels, measured mass; plus box-vs-cylinder pairing (same condition -> trajectories should coincide).
usage: python build_manifest_mass_shape.py --plan plan_mass_shape.json --sub <pack>/05_mass_batch_supplement
writes <sub>/02_labels_and_splits/{manifest_mass_shape.json, labels_mass_shape.csv} and <sub>/04_index_and_audit/{audit.json, sample_audit.jsonl}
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
    ap.add_argument('--sub', required=True)
    a = ap.parse_args()
    sub = Path(a.sub)
    plan = json.loads(Path(a.plan).read_text())
    rows, per, missing, states = [], [], [], {}
    for r in plan:
        d = sub / '01_data' / r['task'] / r['episode_id']
        if not (d / 'episode_complete.json').exists():
            missing.append(r['episode_id'])
            continue
        st = dict(np.load(d / 'states.npz'))
        ec = json.loads((d / 'episode_complete.json').read_text())
        ph = json.loads((d / 'physics_complete.json').read_text())
        row = dict(r, camera_id='camera_a', color='blue', video_sha=ec['video_sha'])
        row.update(labels(r, st))
        rows.append(row)
        q = st['quaternion']
        yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
        qdev = float(np.degrees(2 * np.arccos(np.clip(np.abs((q * q[:1]).sum(1)), 0, 1))).max())
        p, v = st['position'], st['velocity']
        states[(r['condition_id'], r['shape'])] = (p, v)
        per.append(dict(ep=r['episode_id'], shape=r['shape'], mass=r['mass'], max_tilt_deg=ph['max_tilt_deg'],
                        max_abs_omega=ph['max_abs_omega'], max_rot_vs_f0_deg=qdev, yaw_drift_deg=float(np.degrees(np.ptp(yaw))),
                        z_range=[float(p[:, 2].min()), float(p[:, 2].max())], min_margin=ec['min_border_margin'],
                        min_mask=ec['min_mask_pixels'], measured_mass=ph['measured_mass'], speed_mean=row['speed_mean'],
                        vx_end=float(v[-1, 0]), x_end=float(p[-1, 0])))
    assert not missing, f'{len(missing)} episodes missing, e.g. {missing[:3]}'
    pair = []
    for (cond, shape), (p, v) in states.items():
        if shape == 'box' and (cond, 'cylinder') in states:
            p2, v2 = states[(cond, 'cylinder')]
            pair.append((float(np.abs(p - p2).max()), float(np.abs(v - v2).max())))
    out = sub / '02_labels_and_splits'
    out.mkdir(parents=True, exist_ok=True)
    cols = ['episode_id', 'task', 'shape', 'group', 'main_group', 'branch', 'condition_id', 'trajectory_id', 'split_91801', 'split_91802',
            'split_91803', 'mass', 'mass_log10', 'force', 'pulse_start_step', 'pulse_steps', 'start_x', 'start_y', 'speed_mean', 'vx', 'vy',
            'terminal_speed', 'end_x', 'end_y']
    with (out / 'labels_mass_shape.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for shape in ('box', 'cylinder'):
        v = [x for x in per if x['shape'] == shape]
        rr = [r for r in rows if r['shape'] == shape]
        summ[shape] = dict(n=len(v), groups=len({r['group'] for r in rr}), max_tilt_deg=max(x['max_tilt_deg'] for x in v),
                           max_abs_omega=max(x['max_abs_omega'] for x in v), max_rot_vs_f0_deg=max(x['max_rot_vs_f0_deg'] for x in v),
                           max_yaw_drift_deg=max(x['yaw_drift_deg'] for x in v), min_z=min(x['z_range'][0] for x in v),
                           max_z=max(x['z_range'][1] for x in v), min_border_margin=min(x['min_margin'] for x in v),
                           min_mask_pixels=min(x['min_mask'] for x in v),
                           measured_mass=sorted({round(x['measured_mass'], 6) for x in v}),
                           split_groups={s: dict(Counter(r[f'split_{s}'] for r in rr if r['branch'] == 0)) for s in (91801, 91802, 91803)},
                           speed_mean_range=[min(r['speed_mean'] for r in rr), max(r['speed_mean'] for r in rr)],
                           x_end_range=[min(x['x_end'] for x in v), max(x['x_end'] for x in v)])
    summ['box_vs_cylinder'] = dict(pairs=len(pair), max_pos_diff_m=max(x[0] for x in pair) if pair else None,
                                   max_vel_diff_mps=max(x[1] for x in pair) if pair else None)
    pa = sub / '04_index_and_audit'
    pa.mkdir(parents=True, exist_ok=True)
    with (pa / 'sample_audit.jsonl').open('w') as f:
        for x in per:
            f.write(json.dumps(x) + '\n')
    tmp = out / 'manifest_mass_shape.json.tmp'
    tmp.write_text(json.dumps(rows, indent=0))
    tmp.replace(out / 'manifest_mass_shape.json')
    (pa / 'audit.json').write_text(json.dumps(dict(n=len(rows), per_shape=summ), indent=1))
    print(json.dumps(dict(n=len(rows), per_shape=summ), indent=1))


if __name__ == '__main__':
    main()
