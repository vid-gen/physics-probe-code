"""New-shape Genesis MASS batch plan (2026-11-08, an earlier pipeline stage): the main-set mass batch rendered with the two new shapes.

Design = main-set mass batch (genesis_controlled_pack/03_code_and_protocol/high_contrast_motion/plan.py, task 'mass'):
  groups   : the 25 groups that remain in the locked main manifest (04_index_and_audit/locked_manifest.json; plan.py made 32 groups =
             8 pulse durations x 4 onsets, 7 were removed by the historical near-duplicate exclusion).  Each new group gNNN keeps
             the main group's index, pulse duration (pulse_steps, in 1/256 s steps) and onset (pulse_start_step) exactly,
             and copies the main group's split for each seed 91801/91802/91803.
  branches : mass in {0.5, 0.75, 1.0, 1.5} kg (b0..b3), constant force 3 N along +x during the pulse, mode 'horizontal'
             (gravity-compensated, mu = 0.01, start_z 0.25), camera (0,-7.8,3.1)->(0,0,0.25) fov 46, 2 s / 65 frames, prefix 33.
  start    : start_x ~ U(-2.50,-2.40), start_y ~ U(-0.18,0.18) as in plan.py, NEW draws (default_rng(20261108)), one per group
             (shared by the 4 mass branches and the 2 shapes) -> the box column is 'same shape, new start positions'.
  shapes   : box = Box (0.45,0.45,0.45) (= main object); cylinder = upright Cylinder r = 0.45/sqrt(pi), h = 0.45 (same base area,
             height and volume); set_mass(mass) as in the main generator.  Every (group, branch) is rendered with both shapes.
Writes plan_mass_shape.json (locked: refuses to overwrite with different content).
usage: python build_plan_mass_shape.py --main-manifest <locked_manifest.json> [--out plan_mass_shape.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = [91801, 91802, 91803]
SHAPES = {'box': dict(kind='box', size=[0.45, 0.45, 0.45]),
          'cylinder': dict(kind='cylinder', radius=float(0.45 / np.sqrt(np.pi)), height=0.45)}
MASSES = [.5, .75, 1., 1.5]


def make_plan(main_rows):
    m = [r for r in main_rows if r['task'] == 'mass']
    groups = {}
    for r in m:
        gi = int(r['group'].split('_g')[-1])
        key = (r['pulse_steps'], r['pulse_start_step'], tuple(r[f'split_{s}'] for s in SEEDS))
        assert groups.setdefault(gi, key) == key, r['group']
        assert r['force'] == 3. and r['mode'] == 'horizontal' and r['mu'] == .01 and r['start_z'] == .25
    assert len(groups) == 25 and len(m) == 100, (len(groups), len(m))
    rng = np.random.default_rng(20261108)
    starts = {gi: (float(rng.uniform(-2.50, -2.40)), float(rng.uniform(-.18, .18))) for gi in sorted(groups)}
    rows = []
    for shape in SHAPES:
        for gi in sorted(groups):
            dur, onset, sp = groups[gi]
            x, y = starts[gi]
            for b, mass in enumerate(MASSES):
                cond = f'shp_mass_g{gi:03d}_b{b}'
                r = dict(task='mass', group=f'shp_mass_g{gi:03d}', branch=b, condition_id=cond, shape=shape, geometry=SHAPES[shape],
                         trajectory_id=f'{cond}_{shape}', main_group=f'clear18_mass_g{gi:03d}', mass=mass, force=3., mu=.01,
                         gravity=9.81, speed=0., direction=0., omega=0., damping=0., vz=0., velocity_override=None,
                         force_direction=[1., 0., 0.], pulse_start_step=onset, pulse_steps=dur, seconds=2., prefix_frames=33,
                         start_x=x, start_y=y, start_z=.25, mode='horizontal', wall_x=None, cameras=['camera_a'], colors=['blue'],
                         concept=mass)
                for s, v in zip(SEEDS, sp):
                    r[f'split_{s}'] = v
                r['splits'] = {str(s): r[f'split_{s}'] for s in SEEDS}
                r['episode_id'] = r['trajectory_id'] + '_camera_a_blue'
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main-manifest', required=True)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'plan_mass_shape.json'))
    a = ap.parse_args()
    rows = make_plan(json.loads(Path(a.main_manifest).read_text()))
    p = Path(a.out)
    if p.exists():
        assert json.loads(p.read_text()) == rows, 'locked plan differs -- refusing to overwrite'
    else:
        p.write_text(json.dumps(rows, indent=1))
    from collections import Counter
    print(len(rows), Counter((r['shape'], r['split_91801']) for r in rows))


if __name__ == '__main__':
    main()
