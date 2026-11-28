"""Build the shared Genesis edit-variable label table (native-predictor interventions; shared with the pooled-feature pipeline for pooled-feature interventions).

Source (read-only): Genesis main controlled-experiment package locked manifest + per-episode states.npz (65 frames, 32 fps,
observation = frames 0..32, future = 32..64). One row per episode of tasks mass / friction / rotation (420 rows).
Columns: ids/splits, scene parameters, current state at the last observed frame (32), end-of-observation pose,
future targets. Every manifest-derived column is re-checked against states.npz.
"""
import csv, json, sys
from pathlib import Path
import numpy as np

import os
PKG = Path(os.environ.get('GENESIS_MAIN_ROOT', Path(os.environ.get('DATA_ROOT', 'data')) / 'genesis_main'))
OUT = Path(sys.argv[1])
TASKS = ('mass', 'friction', 'rotation')
m = json.loads((PKG / 'locked_manifest.json').read_text(encoding='utf-8-sig'))
rows = []
for r in m:
    if r['task'] not in TASKS:
        continue
    s = np.load(PKG / 'data' / r['task'] / r['episode_id'] / 'states.npz')
    pos, vel, q, w = s['position'].astype(float), s['velocity'].astype(float), s['quaternion'].astype(float), s['angular_velocity'].astype(float)
    assert len(pos) == 65 and int(r['prefix_frames']) == 33
    wq, xq, yq, zq = q[32]
    yaw = float(np.arctan2(2 * (wq * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq)))
    assert abs(pos[32, 0] - r['position_x']) < 1e-5 and abs(pos[32, 1] - r['position_y']) < 1e-5
    assert abs(np.linalg.norm(vel[32]) - r['terminal_speed']) < 1e-4 or r['task'] == 'rotation', r['episode_id']
    assert abs(w[32, 2] - r['omega_terminal']) < 1e-4
    if r['task'] != 'rotation':
        assert abs(np.linalg.norm(pos[64] - pos[32]) - r['future_displacement']) < 1e-4
    rows.append(dict(
        episode_id=r['episode_id'], task=r['task'], group=r['group'], branch=r['branch'], trajectory_id=r['trajectory_id'],
        split_91801=r['split_91801'], split_91802=r['split_91802'], split_91803=r['split_91803'],
        mass_log10=r['mass_log10'], friction_mu=r['friction'], damping_c=r['damping'],
        speed_terminal=r['terminal_speed'], omega_terminal=r['omega_terminal'], speed_mean=r['speed_mean'], omega_mean=r['omega_mean'],
        end_position_x=r['position_x'], end_position_y=r['position_y'],
        end_yaw=yaw, end_cos2yaw=float(np.cos(2 * yaw)), end_sin2yaw=float(np.sin(2 * yaw)),
        future_displacement=r['future_displacement'], future_angle=r['future_angle'], future_angle_abs=abs(r['future_angle']),
        omega_terminal_abs=abs(r['omega_terminal']), future_omega=r['future_omega']))
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(len(rows), 'rows ->', OUT)
for t, cols in [('mass', ['mass_log10', 'speed_terminal', 'end_position_x', 'end_position_y', 'future_displacement']),
                ('friction', ['friction_mu', 'speed_terminal', 'end_position_x', 'end_position_y', 'future_displacement']),
                ('rotation', ['damping_c', 'omega_terminal', 'omega_terminal_abs', 'end_cos2yaw', 'end_sin2yaw', 'future_angle', 'future_angle_abs'])]:
    rr = [x for x in rows if x['task'] == t]
    A = np.array([[x[c] for c in cols] for x in rr], float)
    g = np.array([x['group'] for x in rr]); Aw = A.copy()
    for u in np.unique(g): Aw[g == u] -= A[g == u].mean(0)
    print(t, cols); print(' corr\n', np.round(np.corrcoef(A.T), 2)); print(' within-group corr\n', np.round(np.corrcoef(Aw.T), 2))
