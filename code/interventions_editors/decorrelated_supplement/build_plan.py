"""Decorrelated-supplement plan: two decorrelated Genesis scenes (same renderer / camera / object / fps / prefix as the 1332 set).

mass_dc (128 videos = 32 groups x 4 branches): branch = mass in {0.5, 0.75, 1.0, 1.5} kg; constant force F = 0.8 N along +x from
  t_on = 0.5 s (step 128) to the end; the initial speed is chosen so that the speed at the observation end
  (t = 1 s) equals an independently assigned level v_term in {1.0, 1.5, 2.0, 2.5} m/s: v0 = v_term - (F/m)(1 - t_on).
  -> terminal speed independent of mass (pooled within-group r = 0 by design), mass visible through the acceleration
  after t_on, future displacement depends on BOTH (v_term*1 + F/(2m)*1^2 minus friction).
friction_dc (128 = 32 x 4): branch = mu in {0.12, 0.2, 0.3, 0.4}; object at rest, kicked at t_k = 0.6 s (step 153.6 ->
  frame 19, step 152) to v0 = v_term + mu*g*(1 - t_k) so that the speed at the observation end is the independent
  level v_term in {1.2, 1.6, 2.0, 2.4}; it decelerates (mu) during the visible 0.4 s and in the future.
Group design: v_term levels are assigned to the 4 branches by all 24 permutations + two cyclic 4x4 Latin squares
(8 groups) -> every (param, v_term) combination equally often -> pooled within-group covariance(param, v_term) = 0.
Per branch (not per group) start_x jitter U(-0.4, 0.4) and start_y U(-0.15, 0.15) (decorrelate end position, give the
lateral end position within-group variation).  Splits: 3 seeds (91801..3), groups shuffled -> 15 train / 7 val / 10 test.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
G = 9.81


def level_perms():
    perms = [list(p) for p in itertools.permutations(range(4))]
    latin = [[(i + j) % 4 for j in range(4)] for i in range(4)] + [[(i - j) % 4 for j in range(4)] for i in range(4)]
    return perms + latin


def main():
    rng = np.random.default_rng(20261105)
    rows = []
    for task, params, vlev in [('mass', [0.5, 0.75, 1.0, 1.5], [1.0, 1.5, 2.0, 2.5]),
                               ('friction', [0.12, 0.2, 0.3, 0.4], [1.2, 1.6, 2.0, 2.4])]:
        for g, perm in enumerate(level_perms()):
            for b in range(4):
                v_term = vlev[perm[b]]
                r = dict(task=task, group=f'p14_{task}_g{g:03d}', branch=b, trajectory_id=f'p14_{task}_g{g:03d}_b{b}',
                         gravity=G, direction=0.0, omega=0.0, damping=0.0, vz=0.0, velocity_override=None,
                         force_direction=[1.0, 0.0, 0.0], seconds=2.0, prefix_frames=33, start_z=0.225 if task == 'friction' else 0.25,
                         wall_x=None, cameras=['camera_a'], colors=['blue'], v_term_design=v_term,
                         start_x=float(-2.2 + rng.uniform(-0.4, 0.4)) if task == 'mass' else float(-1.8 + rng.uniform(-0.4, 0.4)),
                         start_y=float(rng.uniform(-0.15, 0.15)))
                if task == 'mass':
                    m, F, t_on = params[b], 0.8, 0.5
                    r.update(mode='horizontal', mass=m, force=F, mu=0.01, speed=float(v_term - F / m * (1 - t_on)),
                             pulse_start_step=128, pulse_steps=512 - 128, kick_step=None, concept=m)
                    assert r['speed'] > 0
                else:
                    mu, t_k = params[b], 152 / 256
                    r.update(mode='sliding_kick', mass=1.0, force=0.0, mu=mu, speed=float(v_term + mu * G * (1 - t_k)),
                             pulse_start_step=0, pulse_steps=0, kick_step=152, concept=mu)
                rows.append(r)
    groups = sorted({r['group'] for r in rows})
    for seed in (91801, 91802, 91803):
        srng = np.random.default_rng(seed)
        for task in ('mass', 'friction'):
            gs = [g for g in groups if f'_{task}_' in g]
            order = srng.permutation(len(gs))
            lab = {}
            for k, i in enumerate(order):
                lab[gs[i]] = 'train' if k < 15 else 'val' if k < 22 else 'test'
            for r in rows:
                if r['task'] == task:
                    r.setdefault('splits', {})[str(seed)] = lab[r['group']]
                    r[f'split_{seed}'] = lab[r['group']]
    (OUT / 'plan_decorrelated.json').write_text(json.dumps(rows, indent=1))
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()
