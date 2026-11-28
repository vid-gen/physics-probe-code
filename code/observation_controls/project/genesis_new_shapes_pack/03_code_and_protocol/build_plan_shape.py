"""New-shape Genesis plan (2026-11-07, an earlier pipeline stage): friction scene + kinematics (signed velocity) scene, each rendered
with two object shapes -- box (the main-set cube 0.45 x 0.45 x 0.45 m) and an upright cylinder.

Design = main set (genesis_controlled_pack/03_code_and_protocol/physics_clearcontrast_20260918/plan.py), only geometry and the
per-group draws change:
  friction   : 32 groups x mu in {0.12, 0.20, 0.30, 0.40} (4 branches), mode 'sliding' (32 settle steps, then initial
               velocity v (cos th, sin th, 0)), start (-2.45, 0, 0.225), mass 1 kg, camera (0,-7.8,3.1)->(0,0,0.25) fov 46,
               2 s / 65 frames, observation prefix 33 frames.  Main set used the 8x4 grid v in linspace(3.21,3.49,8) x
               th in {-5,-1.5,2.5,6.5} deg; here v ~ U(3.21,3.49), th ~ U(-6.5,6.5) deg (new draws, same ranges).
  kinematics : 48 groups x 4 start positions (branches), gravity-compensated box in the air, constant velocity
               vel ~ U([-.60,-.42,-.36],[.60,.42,.36]) (|vel|<.22 -> vx=+-.32, same rule as main), camera (5.6,-9,6)->(0,0,2.4)
               fov 45, 2 s / 65 frames, prefix 33.  New draws, same distribution and the same 4 starts.
  shapes     : box   = Box size (0.45, 0.45, 0.45) (identical to the main object)
               cylinder = upright Cylinder (axis = z), height 0.45, radius 0.45/sqrt(pi) = 0.2539 m -> same base area,
               same height, same volume and same mass (set_mass 1 kg) as the box.
  pairing    : every condition (group, branch) is rendered once with each shape (same physics parameters, same splits).
Splits: main-set rule (plan.py): per seed 91801/2/3, sorted group list shuffled with default_rng(seed); first n//2 train,
next n//4 val, rest test  -> friction 16/8/8 groups (64/32/32 videos per shape), kinematics 24/12/12 (96/48/48).
Random draws: default_rng(20261107).  Writes plan_shape.json next to this file (or --out).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = [91801, 91802, 91803]
SHAPES = {'box': dict(kind='box', size=[0.45, 0.45, 0.45]),
          'cylinder': dict(kind='cylinder', radius=float(0.45 / np.sqrt(np.pi)), height=0.45)}
STARTS = [(-1.30, -.75, 1.35), (1.25, .70, 3.45), (-1.15, .70, 3.30), (1.20, -.65, 1.50)]


def base(task, g, b, shape, **kw):
    cond = f'shp_{task}_g{g:03d}_b{b}'
    r = dict(task=task, group=f'shp_{task}_g{g:03d}', branch=b, condition_id=cond, shape=shape, geometry=SHAPES[shape],
             trajectory_id=f'{cond}_{shape}', mass=1., force=0., mu=.01, gravity=9.81, speed=0., direction=0., omega=0.,
             damping=0., vz=0., velocity_override=None, force_direction=[1., 0., 0.], pulse_start_step=64, pulse_steps=128,
             seconds=2., prefix_frames=33, start_x=-2.45, start_y=0., start_z=.25, mode='horizontal', wall_x=None,
             cameras=['camera_a'], colors=['blue'], concept=0.)
    r.update(kw)
    return r


def make_plan():
    rng = np.random.default_rng(20261107)
    fr = [(float(rng.uniform(3.21, 3.49)), float(rng.uniform(-6.5, 6.5))) for _ in range(32)]
    kin = []
    for g in range(48):
        vel = rng.uniform([-.60, -.42, -.36], [.60, .42, .36]).tolist()
        if np.linalg.norm(vel) < .22:
            vel[0] = .32 if g % 2 else -.32
        kin.append(vel)
    rows = []
    for shape in SHAPES:
        for g, (v, th) in enumerate(fr):
            for b, mu in enumerate([.12, .20, .30, .40]):
                rows.append(base('friction', g, b, shape, mode='sliding', mu=mu, speed=v, direction=th, start_z=.225, concept=mu))
        for g, vel in enumerate(kin):
            for b, (x, y, z) in enumerate(STARTS):
                rows.append(base('kinematics', g, b, shape, mode='kinematics', velocity_override=vel, start_x=x, start_y=y,
                                 start_z=z, concept=float(np.linalg.norm(vel))))
    for task in ('friction', 'kinematics'):
        groups0 = sorted({r['group'] for r in rows if r['task'] == task})
        for seed in SEEDS:
            groups = list(groups0)
            np.random.default_rng(seed).shuffle(groups)
            n = len(groups)
            mapping = {g: 'train' if i < n // 2 else 'val' if i < 3 * n // 4 else 'test' for i, g in enumerate(groups)}
            for r in rows:
                if r['task'] == task:
                    r[f'split_{seed}'] = mapping[r['group']]
    for r in rows:
        r['splits'] = {str(s): r[f'split_{s}'] for s in SEEDS}
        r['episode_id'] = r['trajectory_id'] + '_camera_a_blue'
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'plan_shape.json'))
    a = ap.parse_args()
    rows = make_plan()
    p = Path(a.out)
    if p.exists():
        assert json.loads(p.read_text()) == rows, 'locked plan differs -- refusing to overwrite'
    else:
        p.write_text(json.dumps(rows, indent=1))
    from collections import Counter
    print(len(rows), Counter((r['task'], r['shape']) for r in rows))


if __name__ == '__main__':
    main()
