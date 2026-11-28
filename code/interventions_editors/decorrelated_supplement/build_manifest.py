"""Decorrelated supplement: manifest + labels for the generated decorrelated scenes (after generate_decorrelated.py).

Labels follow PKG physics_clearcontrast_20260918/labels.py:one exactly (same formulas, frame c-1 = observation end),
plus the B label columns of labels_genesis_v1.csv (end_x/end_y, terminal_speed, ...).  Writes
  manifest_decorrelated.json   rows in plan order with the locked-manifest fields the readouts need (task, group, trajectory_id,
                      episode_id, splits, split_<seed>, prefix_frames, video_sha, all label fields)
  labels_decorrelated.csv/.json
and prints the design check: pooled within-group |r| of (param, terminal speed), (param, end_x), (param, end_y).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FPS = 32


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def labels(r, st):
    p, v, w, t, q = st['position'], st['velocity'], st['angular_velocity'], st['time'], st['quaternion']
    c = r['prefix_frames']
    meanv = v[:c].mean(0)
    delta = p[-1] - p[c - 1]
    acc = np.diff(v[:c], axis=0) * FPS
    if r['force'] > 0:
        valid = np.array([(f * 8 >= r['pulse_start_step'] and (f + 1) * 8 <= r['pulse_start_step'] + r['pulse_steps']) for f in range(c - 1)])
        a = acc[valid].mean(0)
    else:
        a = acc.mean(0)
    obs, fut = w[:c, 2], w[c - 1:, 2]
    yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
    out = dict(mass_log10=float(np.log10(r['mass'])), force=r['force'], friction=r['mu'], gravity=r['gravity'], damping=r['damping'],
               speed_mean=float(np.linalg.norm(v[:c], axis=1).mean()), speed_vector_mean=float(np.linalg.norm(meanv)),
               speed_horizontal=float(np.linalg.norm(v[:c, :2], axis=1).mean()), speed_vertical_abs=float(np.abs(v[:c, 2]).mean()),
               vx=float(meanv[0]), vy=float(meanv[1]), vz=float(meanv[2]),
               position_x=float(p[c - 1, 0]), position_y=float(p[c - 1, 1]), position_z=float(p[c - 1, 2]),
               acceleration_x=float(a[0]), acceleration_y=float(a[1]), acceleration_z=float(a[2]), acceleration_mag=float(np.linalg.norm(a)),
               omega_mean=float(np.linalg.norm(w[:c], axis=1).mean()), omega_signed_mean=float(obs.mean()),
               omega_terminal=float(w[c - 1, 2]), future_omega=float(w[-1, 2]),
               direction_cos=float(np.cos(np.deg2rad(r['direction']))), direction_sin=float(np.sin(np.deg2rad(r['direction']))),
               future_displacement=float(np.linalg.norm(delta)), future_displacement_x=float(delta[0]),
               future_displacement_y=float(delta[1]), future_displacement_z=float(delta[2]), future_drop=float(-delta[2]),
               future_angle=float(np.trapezoid(fut, t[c - 1:])), future_velocity_x=float(v[-1, 0]),
               future_velocity_y=float(v[-1, 1]), future_velocity_z=float(v[-1, 2]), future_contact=0,
               initial_speed=float(np.linalg.norm(v[0])), initial_omega=float(w[0, 2]), terminal_speed=float(np.linalg.norm(v[c - 1])),
               observation_seconds=float(t[c - 1]), future_seconds=float(t[-1] - t[c - 1]),
               mu=r['mu'], end_x=float(p[c - 1, 0]), end_y=float(p[c - 1, 1]), start_x0=float(p[0, 0]), start_y0=float(p[0, 1]),
               end_yaw=float(yaw[c - 1]), end_yaw_cos=float(np.cos(4 * yaw[c - 1])), end_yaw_sin=float(np.sin(4 * yaw[c - 1])))
    return out


def wg_r(a, b, g):
    a = a - np.array([a[g == x].mean() for x in g])
    b = b - np.array([b[g == x].mean() for x in g])
    return float(np.corrcoef(a, b)[0, 1])


def main():
    plan = json.loads((HERE / 'plan_decorrelated.json').read_text())
    rows = []
    for r in plan:
        ep = r['trajectory_id'] + '_camera_a_blue'
        d = HERE / 'data' / r['task'] / ep
        st = dict(np.load(d / 'states.npz'))
        row = dict(r, episode_id=ep, camera_id='camera_a', color='blue', video_sha=sha(d / 'video.npz'))
        row.update(labels(r, st))
        rows.append(row)
    (HERE / 'manifest_decorrelated.json').write_text(json.dumps(rows, indent=0))
    cols = ['episode_id', 'task', 'group', 'trajectory_id', 'split_91801', 'split_91802', 'split_91803', 'mass_log10', 'mu',
            'terminal_speed', 'speed_mean', 'end_x', 'end_y', 'end_yaw_sin', 'future_displacement', 'acceleration_x', 'v_term_design']
    with (HERE / 'labels_decorrelated.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    rep = {}
    for task, P in [('mass', 'mass_log10'), ('friction', 'mu')]:
        rr = [r for r in rows if r['task'] == task]
        g = np.array([r['group'] for r in rr])
        col = lambda k: np.array([r[k] for r in rr], float)
        rep[task] = {k: round(wg_r(col(P), col(k), g), 3) for k in ['terminal_speed', 'speed_mean', 'end_x', 'end_y', 'future_displacement']}
        rep[task]['overall_r_terminal_speed'] = round(float(np.corrcoef(col(P), col('terminal_speed'))[0, 1]), 3)
        rep[task]['overall_r_end_x'] = round(float(np.corrcoef(col(P), col('end_x'))[0, 1]), 3)
        rep[task]['min_border_margin'] = min(json.loads((HERE / 'data' / task / r['episode_id'] / 'episode_complete.json').read_text())['min_border_margin'] for r in rr)
        rep[task]['min_mask_pixels'] = min(json.loads((HERE / 'data' / task / r['episode_id'] / 'episode_complete.json').read_text())['min_mask_pixels'] for r in rr)
    (HERE / 'labels_decorrelated.json').write_text(json.dumps(dict(n=len(rows), within_group_r_param_vs=rep,
                                                          manifest=str(HERE / 'manifest_decorrelated.json'), labels=str(HERE / 'labels_decorrelated.csv')), indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
