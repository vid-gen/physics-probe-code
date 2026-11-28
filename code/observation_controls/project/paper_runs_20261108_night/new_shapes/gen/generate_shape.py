"""New-shape generator = main-set generator (genesis_controlled_pack/03_code_and_protocol/physics_clearcontrast_20260918/
generate.py: same scene, ground, surfaces, colours, cameras, DT=1/256, 8 substeps/frame, 32 fps, 384x384 Rasterizer, entity
segmentation mask, 'sliding' = no gravity compensation + 32 settle steps, other modes gravity-compensated) with the output
format of the decorrelated supplement (Genesis_P1-4去相关补充包_20261106/03_code_and_protocol/generate_p14.py:
<data>/<task>/<episode_id>/{video.npz, states.npz, physics_complete.json, episode_complete.json}).
Only change: the target morph is built from row['geometry'] (box size or upright cylinder radius/height); set_mass(1 kg).
usage: python generate_shape.py --plan plan_shape.json --data <dir> [--shard k/n] [--limit N] [--ids a,b]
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
    if r['mode'] in ('kinematics', 'acceleration'):
        return dict(pos=(5.6, -9., 6.), lookat=(0., 0., 2.4), fov=45)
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
    g = r['geometry']
    if g['kind'] == 'box':
        morph = gs.morphs.Box(size=tuple(g['size']), pos=pos)
    elif g['kind'] == 'cylinder':
        morph = gs.morphs.Cylinder(radius=g['radius'], height=g['height'], pos=pos)
    else:
        raise ValueError(g)
    target = scene.add_entity(morph, material=gs.materials.Rigid(rho=1000., friction=r['mu'],
                                                                  gravity_compensation=0. if r['mode'] in ['sliding', 'falling'] else 1.),
                              surface=gs.surfaces.Rough(color=(.12, .38, .87, 1.)))
    cam = scene.add_camera(res=(RES, RES), GUI=False, **camera(r))
    scene.build()
    target.set_mass(r['mass'])
    target.set_dofs_damping([0., 0., 0., 0., 0., r['damping']])
    if r['mode'] == 'sliding':
        for _ in range(32):
            scene.step()
    theta = np.deg2rad(r['direction'])
    vel = r['velocity_override'] if r['velocity_override'] is not None else [r['speed'] * np.cos(theta), r['speed'] * np.sin(theta), r['vz']]
    target.set_dofs_velocity(list(vel) + [0., 0., r['omega']])
    segid = [int(k) for k, v in scene.segmentation_idx_dict.items() if v == int(target.idx)][0]
    return scene, cam, target, segid


def generate_one(gs, r, data):
    from genesis.utils.misc import tensor_to_array as arr
    ep = r['episode_id']
    out = data / r['task'] / ep
    if (out / 'episode_complete.json').exists():
        return False
    out.mkdir(parents=True, exist_ok=True)
    scene, cam, target, segid = build(gs, r)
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
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1)))
        dump(out / 'physics_complete.json', dict(r, state_sha=sha(out / 'states.npz'), measured_mass=float(target.get_mass()),
                                                 frames=count, first_contact_time=None, max_tilt_deg=float(tilt.max()),
                                                 max_abs_omega=float(np.abs(w).max())))
        dump(out / 'episode_complete.json', dict(episode_id=ep, trajectory_id=r['trajectory_id'], group=r['group'],
                                                 condition_id=r['condition_id'], shape=r['shape'],
                                                 camera='camera_a', color='blue', video_sha=sha(out / 'video.npz'),
                                                 state_sha=sha(out / 'states.npz'), min_mask_pixels=int(mask.sum((1, 2)).min()),
                                                 min_border_margin=min(margin), camera_config=camera(r)))
    finally:
        scene.destroy()
        gc.collect()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default='')
    a = ap.parse_args()
    k, n = map(int, a.shard.split('/'))
    rows = json.loads(Path(a.plan).read_text())
    if a.ids:
        keep = set(a.ids.split(','))
        rows = [r for r in rows if r['episode_id'] in keep]
    rows = rows[k::n]
    if a.limit:
        rows = rows[:a.limit]
    import genesis as gs
    gs.init(backend=gs.gpu, precision='32', logging_level='warning', seed=2026110714)
    t0 = time.time()
    for i, r in enumerate(rows):
        new = generate_one(gs, r, Path(a.data))
        if new and (i % 8 == 0 or i == len(rows) - 1):
            print(json.dumps(dict(done=i + 1, total=len(rows), task=r['task'], shape=r['shape'], s=round(time.time() - t0, 1))), flush=True)
    print('GEN_DONE', len(rows), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
