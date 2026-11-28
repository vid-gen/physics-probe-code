"""Decorrelated-supplement generator = Genesis main package physics_clearcontrast_20260918/generate.py (copied; same scene, camera, object, surfaces,
DT=1/256, 8 substeps/frame, 32 fps, 384x384 Rasterizer, entity segmentation mask) with two changes:
  * output root <script dir>/data/<task>/<episode_id>/{video.npz, states.npz, physics_complete.json, episode_complete.json}
    (same file names / keys as the 1332 package);
  * mode 'sliding_kick' (friction_dc): no gravity compensation (as 'sliding'), 32 settle steps, object at rest,
    velocity set at step kick_step (start of frame kick_step/8); 'horizontal' (mass_dc) unchanged (constant force
    pulse from pulse_start_step to the end, initial velocity = speed along +x).
usage: python generate_decorrelated.py [--shard k/n] [--limit N]
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
FPS = 32
DT = 1 / 256
RES = 384


def dump(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    t.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def camera(r):
    return dict(pos=(0., -7.8, 3.1), lookat=(0., 0., .25), fov=46)


def build(gs, r):
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, gravity=(0., 0., -r['gravity'])),
                     rigid_options=gs.options.RigidOptions(enable_collision=True, friction_cone=gs.friction_cone.elliptic),
                     vis_options=gs.options.VisOptions(segmentation_level='entity', background_color=(.88, .90, .94),
                                                       show_world_frame=False, show_cameras=False),
                     renderer=gs.renderers.Rasterizer(), show_viewer=False)
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=r['mu']),
                     surface=gs.surfaces.Rough(color=(.69, .71, .74, 1.)))
    pos = (r['start_x'], r['start_y'], r['start_z'])
    target = scene.add_entity(gs.morphs.Box(size=(.45, .45, .45), pos=pos),
                              material=gs.materials.Rigid(rho=1000., friction=r['mu'],
                                                          gravity_compensation=0. if r['mode'] in ['sliding', 'sliding_kick'] else 1.),
                              surface=gs.surfaces.Rough(color=(.12, .38, .87, 1.)))
    cam = scene.add_camera(res=(RES, RES), GUI=False, **camera(r))
    scene.build()
    target.set_mass(r['mass'])
    target.set_dofs_damping([0., 0., 0., 0., 0., r['damping']])
    if r['mode'] in ('sliding', 'sliding_kick'):
        for _ in range(32):
            scene.step()
    theta = np.deg2rad(r['direction'])
    vel = [r['speed'] * np.cos(theta), r['speed'] * np.sin(theta), r['vz']]
    if r['mode'] == 'sliding_kick':
        target.set_dofs_velocity([0.] * 6)
    else:
        target.set_dofs_velocity(list(vel) + [0., 0., r['omega']])
    segid = [int(k) for k, v in scene.segmentation_idx_dict.items() if v == int(target.idx)][0]
    return scene, cam, target, segid, vel


def generate_one(gs, r):
    from genesis.utils.misc import tensor_to_array as arr
    ep = r['trajectory_id'] + '_camera_a_blue'
    out = DATA / r['task'] / ep
    if (out / 'episode_complete.json').exists():
        return False
    out.mkdir(parents=True, exist_ok=True)
    scene, cam, target, segid, vel = build(gs, r)
    rgb, mask, pos, v_, quat, omega, forces = [], [], [], [], [], [], []
    count = round(r['seconds'] * FPS) + 1
    try:
        for f in range(count):
            rendered = cam.render(rgb=True, depth=False, segmentation=True, colorize_seg=False, normal=False)
            rgb.append(arr(rendered[0]).astype(np.uint8).copy())
            mask.append((arr(rendered[2]) == segid).astype(np.uint8))
            pos.append(arr(target.get_pos()).copy()); v_.append(arr(target.get_vel()).copy())
            quat.append(arr(target.get_quat()).copy()); omega.append(arr(target.get_ang()).copy())
            active = r['pulse_start_step'] <= f * 8 < r['pulse_start_step'] + r['pulse_steps']
            forces.append(np.array(r['force_direction']) * r['force'] * active)
            if f == count - 1:
                break
            for sub in range(8):
                step = f * 8 + sub
                if r['mode'] == 'sliding_kick' and step == r['kick_step']:
                    target.set_dofs_velocity(list(vel) + [0., 0., 0.])
                active = r['pulse_start_step'] <= step < r['pulse_start_step'] + r['pulse_steps']
                force = np.array(r['force_direction']) * r['force'] * active
                target.control_dofs_force(force.tolist() + [0., 0., 0.])
                scene.step()
        p, v, q, w = np.array(pos), np.array(v_), np.array(quat), np.array(omega)
        np.savez_compressed(out / 'states.npz', position=p, velocity=v, quaternion=q, angular_velocity=w,
                            time=np.arange(count) / FPS, wall_contact=np.zeros(count, bool), force_frame_start=np.array(forces))
        rgb, mask = np.stack(rgb), np.stack(mask)
        np.savez_compressed(out / 'video.npz', rgb=rgb, target_mask=mask)
        margin = []
        for m in mask:
            yy, xx = np.nonzero(m)
            margin.append(int(min(xx.min(), RES - 1 - xx.max(), yy.min(), RES - 1 - yy.max())) if len(xx) else -1)
        dump(out / 'physics_complete.json', dict(r, state_sha=sha(out / 'states.npz'), measured_mass=float(target.get_mass()),
                                                 frames=count, first_contact_time=None))
        dump(out / 'episode_complete.json', dict(episode_id=ep, trajectory_id=r['trajectory_id'], group=r['group'],
                                                 camera='camera_a', color='blue', video_sha=sha(out / 'video.npz'),
                                                 state_sha=sha(out / 'states.npz'), min_mask_pixels=int(mask.sum((1, 2)).min()),
                                                 min_border_margin=min(margin), camera_config=camera(r)))
    finally:
        scene.destroy()
        gc.collect()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    k, n = map(int, a.shard.split('/'))
    rows = json.loads((HERE / 'plan_decorrelated.json').read_text())[k::n]
    if a.limit:
        rows = rows[:a.limit]
    import genesis as gs
    gs.init(backend=gs.gpu, precision='32', logging_level='warning', seed=2026110514)
    t0 = time.time()
    for i, r in enumerate(rows):
        new = generate_one(gs, r)
        if new and (i % 8 == 0 or i == len(rows) - 1):
            print(json.dumps(dict(done=i + 1, total=len(rows), task=r['task'], s=round(time.time() - t0, 1))), flush=True)
    print('GEN_DONE', len(rows), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
