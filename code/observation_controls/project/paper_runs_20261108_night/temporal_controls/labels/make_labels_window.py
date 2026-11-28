"""an earlier pipeline stage (paper_runs_20261108_night): Genesis main-set labels re-derived from states.npz for a given observation window.

Window c (number of observed frames, frames 0..c-1, observation end = frame c-1, trajectory end = frame 64):
  w32 : c = 32 (frames 0..31)  -- the 'first 32 frames' input of the 32-frame models (DINOv3-L, V-JEPA2.1-L, Qwen3-VL-8B vision
        tower, VGGT-1B)
  w33 : c = 33 (frames 0..32)  -- the 33-frame models (LTX-2.5: 1+8k frames; Cosmos-Predict2.5: 1+4k frames). For every task
        except gravity this is exactly the previous rounds' window (manifest prefix_frames = 33); gravity had prefix 17 before.
Formulas = PKG/03_code_and_protocol/physics_clearcontrast_20260918/labels.py:one (manifest labels: speed_mean, vx/vy/vz = mean velocity
over the observed frames, position_* at frame c-1, future_* from frame c-1 to the end, ...) + B's labels_genesis_v1 extra columns
(paper_runs_20261105/base_pipeline/labels/make_labels.py: end_x/end_y, end_yaw_sin/cos, terminal_speed, omega_terminal, ...).
Self-check: with c = manifest prefix_frames the code reproduces every manifest label (rel 1e-6) and every v1 column.
Scene parameters (mass, mu, damping, force, gravity, direction) do not depend on the window.
Gravity batch: its videos have only 33 frames, so it keeps its previous window (prefix 17 = frames 0..16) in both files.
usage: python -I make_labels_window.py   (writes both windows + diff report)
"""
from __future__ import annotations

import os
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
sys.path.insert(0, str(ROOT / 'dinov3/core/src'))
from mass_probe.genesis import data as D

OUT = ROOT / 'paper_runs_20261108_night/results/genesis_temporal/labels'
V1 = ROOT / 'paper_runs_20261105/base_pipeline/labels/labels_genesis_v1.csv'
FPS = 32
MANIFEST_KEYS = ['mass_log10', 'force', 'friction', 'gravity', 'damping', 'speed_mean', 'speed_vector_mean', 'speed_horizontal',
                 'speed_vertical_abs', 'vx', 'vy', 'vz', 'position_x', 'position_y', 'position_z', 'acceleration_x', 'acceleration_y',
                 'acceleration_z', 'acceleration_mag', 'omega_mean', 'omega_signed_mean', 'omega_terminal', 'future_omega',
                 'direction_cos', 'direction_sin', 'future_displacement', 'future_displacement_x', 'future_displacement_y',
                 'future_displacement_z', 'future_drop', 'future_angle', 'future_velocity_x', 'future_velocity_y',
                 'future_velocity_z', 'future_contact', 'initial_speed', 'initial_omega', 'terminal_speed', 'observation_seconds',
                 'future_seconds']


def yaw_of(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def one(r, c):
    d = D.episode_dir(r)
    s = dict(np.load(d / 'states.npz'))
    meta = json.loads((d / 'physics_complete.json').read_text())
    p, v, w, t, q = s['position'], s['velocity'], s['angular_velocity'], s['time'], s['quaternion']
    assert 2 < c < len(t)
    meanv = v[:c].mean(0)
    delta = p[-1] - p[c - 1]
    acceleration = np.diff(v[:c], axis=0) * FPS
    if r['force'] > 0:
        valid = np.array([(f * 8 >= r['pulse_start_step'] and (f + 1) * 8 <= r['pulse_start_step'] + r['pulse_steps']) for f in range(c - 1)])
        assert valid.any()
        a = acceleration[valid].mean(0)
    else:
        a = acceleration.mean(0)
    observed, future = w[:c, 2], w[c - 1:, 2]
    m = dict(mass_log10=float(np.log10(r['mass'])), force=r['force'], friction=r['mu'], gravity=r['gravity'], damping=r['damping'],
             speed_mean=float(np.linalg.norm(v[:c], axis=1).mean()), speed_vector_mean=float(np.linalg.norm(meanv)),
             speed_horizontal=float(np.linalg.norm(v[:c, :2], axis=1).mean()), speed_vertical_abs=float(np.abs(v[:c, 2]).mean()),
             vx=float(meanv[0]), vy=float(meanv[1]), vz=float(meanv[2]),
             position_x=float(p[c - 1, 0]), position_y=float(p[c - 1, 1]), position_z=float(p[c - 1, 2]),
             acceleration_x=float(a[0]), acceleration_y=float(a[1]), acceleration_z=float(a[2]), acceleration_mag=float(np.linalg.norm(a)),
             omega_mean=float(np.linalg.norm(w[:c], axis=1).mean()), omega_signed_mean=float(observed.mean()),
             omega_terminal=float(w[c - 1, 2]), future_omega=float(w[-1, 2]),
             direction_cos=float(np.cos(np.deg2rad(r['direction']))), direction_sin=float(np.sin(np.deg2rad(r['direction']))),
             future_displacement=float(np.linalg.norm(delta)), future_displacement_x=float(delta[0]), future_displacement_y=float(delta[1]),
             future_displacement_z=float(delta[2]), future_drop=float(-delta[2]), future_angle=float(np.trapezoid(future, t[c - 1:])),
             future_velocity_x=float(v[-1, 0]), future_velocity_y=float(v[-1, 1]), future_velocity_z=float(v[-1, 2]),
             future_contact=int(meta['first_contact_time'] is not None and t[c - 1] < meta['first_contact_time'] <= t[-1]),
             initial_speed=float(np.linalg.norm(v[0])), initial_omega=float(w[0, 2]), terminal_speed=float(np.linalg.norm(v[c - 1])),
             observation_seconds=float(t[c - 1]), future_seconds=float(t[-1] - t[c - 1]))
    yaw = np.unwrap(yaw_of(q))
    sym = 2 if r['mode'] == 'rotation' else 4
    disp_obs = p[c - 1, :2] - p[0, :2]
    ang = np.deg2rad(float(r['direction']))
    u_al, u_ac = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    v1 = dict(mass=float(r['mass']), mu=float(r['mu']), terminal_speed_xy=float(np.linalg.norm(v[c - 1, :2])),
              omega_terminal_abs=abs(m['omega_terminal']), omega_mean_abs=float(np.abs(w[:c, 2]).mean()),
              end_x=m['position_x'], end_y=m['position_y'], end_z=m['position_z'],
              end_along=float(p[c - 1, :2] @ u_al), end_across=float(p[c - 1, :2] @ u_ac), start_x=float(p[0, 0]), start_y=float(p[0, 1]),
              obs_disp_along=float(disp_obs @ u_al), obs_disp_across=float(disp_obs @ u_ac), final_x=float(p[-1, 0]), final_y=float(p[-1, 1]),
              end_yaw=float(yaw[c - 1]), start_yaw=float(yaw[0]), yaw_sym=sym, end_yaw_cos=float(np.cos(sym * yaw[c - 1])),
              end_yaw_sin=float(np.sin(sym * yaw[c - 1])), future_angle_abs=abs(m['future_angle']))
    head = dict(episode_id=r['episode_id'], task=r['task'], group=r['group'], trajectory_id=r['trajectory_id'],
                split_91801=r['splits']['91801'], split_91802=r['splits']['91802'], split_91803=r['splits']['91803'],
                window_frames=c, observation_end_frame=c - 1, manifest_prefix_frames=int(r['prefix_frames']))
    return dict(head, **m, **v1)


def close(a, b):
    return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))


def main():
    rows = D.load_manifest()
    v1 = {r['episode_id']: r for r in csv.DictReader(V1.open())}
    nchk = 0
    for r in rows:
        o = one(r, int(r['prefix_frames']))
        for k in MANIFEST_KEYS:
            assert close(o[k], r[k]), (r['episode_id'], k, o[k], r[k])
        b = v1[r['episode_id']]
        for k in ('terminal_speed_xy', 'omega_terminal_abs', 'omega_mean_abs', 'end_x', 'end_y', 'end_along', 'end_across',
                  'obs_disp_along', 'obs_disp_across', 'end_yaw', 'end_yaw_cos', 'end_yaw_sin', 'future_displacement', 'future_angle'):
            assert close(o[k], b[k]), (r['episode_id'], k, o[k], b[k])
        nchk += 1
    print('self-check ok: manifest labels + v1 columns reproduced for', nchk, 'rows')
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {}
    for c in (32, 33):
        recs[c] = [one(r, c if r['task'] != 'gravity' else int(r['prefix_frames'])) for r in rows]
        path = OUT / f'labels_genesis_w{c}.csv'
        with path.open('w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(recs[c][0]))
            wr.writeheader()
            wr.writerows(recs[c])
        print('wrote', path, hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    num = [k for k in recs[32][0] if k not in ('episode_id', 'task', 'group', 'trajectory_id', 'split_91801', 'split_91802',
                                                  'split_91803')]
    lines = ['Genesis main set: labels for the first-32-frame window (w32, c=32, observation end = frame 31) vs the previous',
             'rounds\' labels (manifest / labels_genesis_v1: c = 33, observation end = frame 32; gravity c = 17).',
             'Per task and column: max |new-old|, std(old) within the task, Pearson r(new, old). Only columns that change are listed.', '']
    tasks = sorted({r['task'] for r in rows})
    prev = [one(r, int(r['prefix_frames'])) for r in rows]
    summ = {}
    for task in tasks:
        ii = [i for i, r in enumerate(rows) if r['task'] == task]
        for k in num:
            if k in ('window_frames', 'observation_end_frame', 'manifest_prefix_frames'):
                continue
            a = np.array([float(recs[32][i][k]) for i in ii])
            b = np.array([float(prev[i][k]) for i in ii])
            d = float(np.abs(a - b).max())
            if d <= 1e-9:
                continue
            sd = float(b.std())
            r_ = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')
            summ.setdefault(task, {})[k] = dict(max_abs_diff=d, std_old=sd, r=r_)
            lines.append(f'{task:12s} {k:24s} max|diff| {d:10.4g}   std(old) {sd:10.4g}   r {r_:.6f}')
        lines.append('')
    (OUT / 'w32_vs_previous_labels.txt').write_text('\n'.join(lines))
    doc = dict(files={f'labels_genesis_w{c}.csv': hashlib.sha256((OUT / f'labels_genesis_w{c}.csv').read_bytes()).hexdigest() for c in (32, 33)},
               n=len(rows), order='locked manifest order (= D.load_manifest())',
               windows={'w32': 'c=32, frames 0..31 observed, observation end = frame 31; used with DINOv3-L, V-JEPA2.1-L, Qwen3-VL-8B vision '
                                'tower, VGGT-1B (32-frame input). Gravity rows keep prefix 17 (their videos have only 33 frames).',
                        'w33': 'c=33, frames 0..32, observation end = frame 32; used with LTX-2.5 and Cosmos-Predict2.5-2B (33-frame input). '
                               'Identical to the previous labels for every task.'},
               formulas='labels.py:one of the Genesis package + labels_genesis_v1 extra columns + future_angle_abs = |future_angle|',
               self_check=f'with c = manifest prefix the code reproduces all manifest labels and v1 columns (rel 1e-6), {nchk} rows',
               changed_columns_w32=summ)
    (OUT / 'labels_genesis_windows.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
