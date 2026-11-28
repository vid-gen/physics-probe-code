"""Unified Genesis label file (1332 episodes, canonical manifest order) used by the Genesis readouts and the
interventions.

Reads only DATA_ROOT/genesis_main/episodes/<task>/<episode>/states.npz + physics_complete.json and the locked manifest
(read-only).
1. Re-derives a set of existing manifest labels from states (labels.py:one conventions) and asserts equality
   -> proves our state indexing (prefix c, frame c-1 = observation end, frame -1 = trajectory end) is right.
2. Adds new labels needed by the pooled and native-predictor interventions:
   end-of-observation position (x, y, and the component along / across the motion direction),
   trajectory-end position, start position, end-of-observation yaw of the target (bar 1.5x0.3x0.2 in rotation,
   180-degree symmetric -> cos(2*yaw), sin(2*yaw); cube 0.45 elsewhere -> 90-degree symmetric -> cos(4*yaw), sin(4*yaw)),
   terminal speed / angular speed (current state), mu, damping, speed magnitudes.
Output: labels_genesis_v1.csv (+ .json with column docs and sha256).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'genesis_data'))
from mass_probe.genesis import data as D

OUT = Path(__file__).resolve().parent
FPS = 32


def yaw_of(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def one(r):
    d = D.episode_dir(r)
    s = dict(np.load(d / 'states.npz'))
    p, v, w, t, q = s['position'], s['velocity'], s['angular_velocity'], s['time'], s['quaternion']
    c = int(r['prefix_frames'])
    chk = dict(position_x=float(p[c - 1, 0]), position_y=float(p[c - 1, 1]), position_z=float(p[c - 1, 2]),
               terminal_speed=float(np.linalg.norm(v[c - 1])), omega_terminal=float(w[c - 1, 2]),
               future_displacement=float(np.linalg.norm(p[-1] - p[c - 1])),
               speed_mean=float(np.linalg.norm(v[:c], axis=1).mean()), future_omega=float(w[-1, 2]),
               future_angle=float(np.trapezoid(w[c - 1:, 2], t[c - 1:])))
    for k, val in chk.items():
        assert abs(val - float(r[k])) <= 1e-6 * max(1.0, abs(float(r[k]))), (r['episode_id'], k, val, r[k])
    yaw = np.unwrap(yaw_of(q))
    sym = 2 if r['mode'] == 'rotation' else 4
    disp_obs = p[c - 1, :2] - p[0, :2]
    ang = np.deg2rad(float(r['direction']))
    u_along = np.array([np.cos(ang), np.sin(ang)])
    u_across = np.array([-np.sin(ang), np.cos(ang)])
    out = dict(
        episode_id=r['episode_id'], task=r['task'], group=r['group'], trajectory_id=r['trajectory_id'],
        split_91801=r['splits']['91801'], split_91802=r['splits']['91802'], split_91803=r['splits']['91803'],
        mass=float(r['mass']), mass_log10=float(r['mass_log10']), mu=float(r['mu']), damping=float(r['damping']),
        terminal_speed=chk['terminal_speed'], terminal_speed_xy=float(np.linalg.norm(v[c - 1, :2])),
        omega_terminal=chk['omega_terminal'], omega_terminal_abs=abs(chk['omega_terminal']),
        speed_mean=chk['speed_mean'], omega_mean_abs=float(np.abs(w[:c, 2]).mean()),
        end_x=chk['position_x'], end_y=chk['position_y'], end_z=chk['position_z'],
        end_along=float(p[c - 1, :2] @ u_along), end_across=float(p[c - 1, :2] @ u_across),
        start_x=float(p[0, 0]), start_y=float(p[0, 1]),
        obs_disp_along=float(disp_obs @ u_along), obs_disp_across=float(disp_obs @ u_across),
        final_x=float(p[-1, 0]), final_y=float(p[-1, 1]),
        end_yaw=float(yaw[c - 1]), start_yaw=float(yaw[0]), yaw_sym=sym,
        end_yaw_cos=float(np.cos(sym * yaw[c - 1])), end_yaw_sin=float(np.sin(sym * yaw[c - 1])),
        future_displacement=chk['future_displacement'], future_angle=chk['future_angle'], future_omega=chk['future_omega'],
    )
    return out


def main():
    rows = D.load_manifest()
    recs = [one(r) for r in rows]
    cols = list(recs[0])
    path = OUT / 'labels_genesis_v1.csv'
    with path.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(recs)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    doc = dict(file=path.name, sha256=sha, n=len(recs), order='locked manifest original order (= D.load_manifest())',
               source='states.npz (position/velocity/angular_velocity/quaternion/time, 32 fps, 65 frames); c = prefix_frames; '
                      'observation end = frame c-1; trajectory end = frame -1',
               check='position_xyz, terminal_speed, omega_terminal, future_displacement, speed_mean, future_omega, future_angle '
                     're-derived from states == manifest (rel 1e-6) for all 1332 rows',
               columns={
                   'end_x/end_y/end_z': 'world position at observation end (== manifest position_x/y/z)',
                   'end_along/end_across': 'end xy position projected on the commanded motion direction / its normal',
                   'start_x/start_y': 'world position at frame 0', 'final_x/final_y': 'world position at trajectory end (future, not visible)',
                   'obs_disp_along/across': 'observed displacement frame0->c-1 along/across motion direction',
                   'end_yaw': 'unwrapped yaw (rad, z-axis) at observation end; start_yaw at frame 0',
                   'end_yaw_cos/sin': 'cos/sin(yaw_sym*end_yaw); yaw_sym=2 for the rotation bar (1.5x0.3x0.2, 180 deg symmetric), 4 for cubes',
                   'terminal_speed': '|v| at observation end (current state); terminal_speed_xy horizontal part',
                   'omega_terminal': 'signed z angular velocity at observation end (current state); _abs = |.|',
                   'mu/damping/mass_log10': 'scene parameters (generator inputs)',
               })
    (OUT / 'labels_genesis_v1.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    print('wrote', path, len(recs), sha[:16])


if __name__ == '__main__':
    main()
