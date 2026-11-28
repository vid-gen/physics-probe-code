"""Material sliding dataset. Run Genesis only on <node>; no assets modified.

The solver receives the reference Box/Cylinder primitive. A UV mesh is attached
as one visual geom before build; no mesh collision or extra rigid body is used.
PBR values are assigned on that mesh because native surface conversion drops
metallic/roughness maps in this Genesis Rasterizer release.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('LP_NUM_THREADS', '2')
import argparse
import gc
import hashlib
import json
import shutil
import resource
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

FPS, DT, RES = 32, 1 / 256, 384


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class ResourceSampler:
    """Per-simulation RSS and own-PID GPU memory, including GL allocations."""
    def __init__(self):
        self.stop_event = threading.Event()
        self.rss_peak_mb = 0.0
        self.gpu_peak_mb = None
        self.gpu_samples = 0
        self.gpu_device_peaks_mb = {}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        try:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    self.rss_peak_mb = max(self.rss_peak_mb, float(line.split()[1]) / 1024)
        except OSError:
            pass
        try:
            from renderer_probe import nvml_inventory
            own = []
            for device in nvml_inventory():
                values = [p['used_gpu_memory_bytes'] for p in device['own_compute'] + device['own_graphics']]
                values = [float(v) / 2**20 for v in values if 0 <= v < 2**60]
                if values:
                    mb = max(values)
                    own.append(mb)
                    uuid = device['uuid']
                    self.gpu_device_peaks_mb[uuid] = max(self.gpu_device_peaks_mb.get(uuid, 0.), mb)
            if own:
                self.gpu_samples += 1
                self.gpu_peak_mb = max(self.gpu_peak_mb or 0., sum(own))
                return
        except Exception:
            pass
        try:
            p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
            own = []
            for line in p.stdout.splitlines():
                fields = line.split(',')
                if len(fields) == 2 and fields[0].strip() == str(os.getpid()):
                    own.append(float(fields[1]))
            if own:
                self.gpu_samples += 1
                self.gpu_peak_mb = max(self.gpu_peak_mb or 0., sum(own))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    def _run(self):
        self.sample()
        while not self.stop_event.wait(1.0):
            self.sample()

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=6)
        self.sample()
        return dict(rss_peak_mb=self.rss_peak_mb, gpu_peak_mb=self.gpu_peak_mb,
                    gpu_samples=self.gpu_samples, gpu_device_peaks_mb=self.gpu_device_peaks_mb, sampling_interval_s=1.0,
                    gpu_measurement='NVML own PID graphics+compute deduplicated per GPU; nvidia-smi compute fallback; persistent process allocations included')


def asset_path(value, root):
    path = Path(value)
    return path if path.is_absolute() else root / path


def visual_mesh(gs, r, asset_root):
    """Construct only visual data; preserve imported UVs and explicit PBR."""
    import trimesh
    from PIL import Image
    mesh_path = asset_path(r['visual_mesh_file'], asset_root)
    tmesh = trimesh.load(mesh_path, force='mesh', process=False)
    uv = np.asarray(tmesh.visual.uv).copy()
    if uv.shape != (len(tmesh.vertices), 2):
        raise ValueError(f'UV missing/invalid: {mesh_path}')
    s = r['surface']
    texture_path = r.get('texture_file')
    if texture_path:
        image = Image.open(asset_path(texture_path, asset_root)).convert('RGB')
    else:
        image = Image.new('RGB', (2, 2), tuple(round(255 * x) for x in r['color_rgb'][:3]))
    alpha = float(s.get('opacity', 1.))
    mat_args = dict(baseColorTexture=image, baseColorFactor=[1., 1., 1., alpha],
                    metallicFactor=float(s.get('metallic', 0.)),
                    roughnessFactor=float(s.get('roughness', 1.)),
                    alphaMode='BLEND' if alpha < 1 else 'OPAQUE', doubleSided=False)
    for field, key in [('normal_texture_file', 'normalTexture'),
                       ('metallic_roughness_texture_file', 'metallicRoughnessTexture')]:
        if r.get(field):
            mat_args[key] = Image.open(asset_path(r[field], asset_root)).convert('RGB')
    tmesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(**mat_args))
    surface = gs.surfaces.Default(diffuse_texture=gs.textures.ImageTexture(image_array=np.asarray(image).copy()),
                                  metallic=float(s.get('metallic', 0.)),
                                  roughness=float(s.get('roughness', 1.)), opacity=alpha,
                                  ior=float(s.get('ior', 1.5)), smooth=False, vis_mode='visual')
    genesis_uv = uv.copy()
    genesis_uv[:, 1] = 1 - genesis_uv[:, 1]
    return gs.Mesh(mesh=tmesh, surface=surface, uvs=genesis_uv,
                   metadata={'mesh_path': str(mesh_path), 'is_visual_overwritten': False})


def build(gs, r, asset_root, primitive_visual=False):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, gravity=(0., 0., -float(r.get('gravity', 9.81)))),
        rigid_options=gs.options.RigidOptions(enable_collision=True, friction_cone=gs.friction_cone.elliptic),
        vis_options=gs.options.VisOptions(segmentation_level='entity', background_color=(.88, .90, .94),
                                         show_world_frame=False, show_cameras=False),
        renderer=gs.renderers.Rasterizer(), show_viewer=False)
    mu = float(r['friction'])
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=mu),
                     surface=gs.surfaces.Rough(color=(.69, .71, .74, 1.)))
    g, pos = r['geometry'], tuple(r['start'])
    if g['kind'] == 'box':
        morph = gs.morphs.Box(size=tuple(g['size']), pos=pos, visualization=primitive_visual)
    elif g['kind'] == 'cylinder':
        morph = gs.morphs.Cylinder(radius=g['radius'], height=g['height'], pos=pos,
                                   visualization=primitive_visual)
    else:
        raise ValueError(g)
    target = scene.add_entity(morph, material=gs.materials.Rigid(rho=1000., friction=mu,
                                                                gravity_compensation=0.),
                              surface=gs.surfaces.Rough(color=tuple(r['color_rgb'][:3]) + (1.,)))
    if not primitive_visual:
        assert len(target.links) == 1 and len(target.vgeoms) == 0
        target.links[0]._add_vgeom(vmesh=visual_mesh(gs, r, asset_root),
                                   init_pos=np.zeros(3, dtype=gs.np_float),
                                   init_quat=np.array([1., 0., 0., 0.], dtype=gs.np_float))
    assert len(target.geoms) == 1
    expected_type = gs.GEOM_TYPE.BOX if g['kind'] == 'box' else gs.GEOM_TYPE.CYLINDER
    expected_data = g['size'] if g['kind'] == 'box' else [g['radius'], g['height']]
    assert target.geoms[0].type == expected_type
    native_data = target.geoms[0].data
    assert np.allclose(native_data[:len(expected_data)], expected_data, atol=1e-8, rtol=1e-7)
    assert np.allclose(native_data[len(expected_data):], 0., atol=1e-12)
    cameras = [scene.add_camera(res=(RES, RES), GUI=False,
                                **{key: c['config'][key] for key in ('pos', 'lookat', 'fov')})
               for c in r['cameras']]
    scene.build()
    target.set_mass(float(r['mass']))
    target.set_dofs_damping([0.] * 6)
    for _ in range(32):
        scene.step()
    theta = np.deg2rad(r['direction'])
    target.set_dofs_velocity([r['speed'] * np.cos(theta), r['speed'] * np.sin(theta), 0., 0., 0., 0.])
    segid = [int(k) for k, v in scene.segmentation_idx_dict.items() if v == int(target.idx)][0]
    return scene, cameras, target, segid


def renderer_backend(scene):
    """Inspect the already-created context; never select or initialize another device."""
    result = dict(CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  requested_EGL_DEVICE_ID=os.environ.get('EGL_DEVICE_ID'))
    platform = scene.visualizer.rasterizer._renderer._platform
    restore = platform.save_current_context()
    try:
        platform.make_current()
        from OpenGL import GL
        for key, token in [('renderer', GL.GL_RENDERER), ('vendor', GL.GL_VENDOR), ('version', GL.GL_VERSION)]:
            value = GL.glGetString(token)
            result[key] = value.decode() if value else None
        device = getattr(platform, '_egl_device', None)
        result['selected_egl_drm'] = device.name if device is not None else None
        if device is not None:
            from genesis.ext.pyrender.platforms import egl as E
            from renderer_probe import egl_cuda_identity
            ext = E._eglQueryDeviceStringEXT(device._display, 0x3055)
            result['selected_egl_cuda_identity'] = egl_cuda_identity(E, device, ext.decode() if ext else '')
        if result['selected_egl_drm']:
            pci_path = Path('/sys/class/drm') / Path(result['selected_egl_drm']).name / 'device'
            result['selected_egl_pci'] = pci_path.resolve().name if pci_path.exists() else None
        try:
            from renderer_probe import nvml_inventory
            result['own_pid_gpu_devices'] = [r for r in nvml_inventory() if r['own_compute'] or r['own_graphics']]
        except Exception as exc:
            result['gpu_device_telemetry_error'] = repr(exc)
    except Exception as exc:
        result['error'] = repr(exc)
    finally:
        if restore is not None:
            restore()
        else:
            platform.make_uncurrent()
    return result


def save_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def render_input_sha(row, count, asset_root, primitive_visual):
    assets = {}
    for key in ('visual_mesh_file', 'texture_file', 'normal_texture_file', 'metallic_roughness_texture_file'):
        if row.get(key):
            assets[key] = sha(asset_path(row[key], asset_root))
    payload = dict(row=row, frames=count, primitive_visual=bool(primitive_visual),
                   asset_content_sha256=assets, renderer_contract_version=1,
                   generator_source_sha256=sha(Path(__file__)),
                   renderer_probe_source_sha256=sha(Path(__file__).with_name('renderer_probe.py')))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def episode_matches(out, fingerprint, count):
    required = ('video.npz', 'states.npz', 'physics_complete.json', 'episode_complete.json')
    if not all((out / name).is_file() for name in required):
        return False
    try:
        meta = json.loads((out / 'episode_complete.json').read_text())
        physics = json.loads((out / 'physics_complete.json').read_text())
        return (meta.get('frames') == count and meta.get('render_input_sha') == fingerprint
                and physics.get('render_input_sha') == fingerprint
                and meta.get('video_sha') == sha(out / 'video.npz')
                and meta.get('state_sha') == sha(out / 'states.npz'))
    except (OSError, ValueError, TypeError):
        return False


def generate_one(gs, r, data, asset_root, frames=None, force=False, primitive_visual=False, binding_proof=None):
    from genesis.utils.misc import tensor_to_array as arr
    count = int(frames or r.get('frames', 65))
    if count <= 0:
        raise ValueError('frames must be positive')
    fingerprint = render_input_sha(r, count, asset_root, primitive_visual)
    outputs = [data / c['set'] / c['episode_id'] for c in r['cameras']]
    if not force and all(episode_matches(p, fingerprint, count) for p in outputs):
        return None
    for out in outputs:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'episode_complete.json').unlink(missing_ok=True)
    sampler = ResourceSampler().start()
    start = time.perf_counter()
    timings = dict(trajectory_id=r['trajectory_id'], design=r['design'], shape=r['shape'],
                   material=r['material'], frames=count, cameras=len(outputs), pid=os.getpid(),
                   hostname=socket.gethostname(), build_s=0., render_s=0., step_s=0., write_s=0.,
                   egl_binding_proof=binding_proof)
    scene = None
    complete = []
    try:
        t = time.perf_counter()
        scene, cams, target, segid = build(gs, r, asset_root, primitive_visual)
        timings['build_s'] = time.perf_counter() - t
        timings['renderer_backend'] = renderer_backend(scene)
        if binding_proof is not None:
            from renderer_probe import normalize_uuid
            actual_uuid = timings['renderer_backend'].get('selected_egl_cuda_identity', {}).get('uuid', '')
            if normalize_uuid(actual_uuid) != binding_proof['cuda_uuid']:
                raise RuntimeError('EGL_BINDING_VERIFICATION_FAILED: actual context CUDA UUID='
                                   + str(actual_uuid) + ' expected=' + binding_proof['cuda_uuid'])
        measured_mass = float(target.get_mass())
        native_collision = dict(type=str(target.geoms[0].type),
                                data=np.asarray(target.geoms[0].data).tolist(),
                                vertices_sha=hashlib.sha256(target.geoms[0].get_trimesh().vertices.tobytes()).hexdigest())
        vmesh = target.vgeoms[0].get_trimesh()
        visual_geometry = dict(vertices=len(vmesh.vertices), faces=len(vmesh.faces),
                               bounds=np.asarray(vmesh.bounds).tolist(),
                               vertices_sha=hashlib.sha256(vmesh.vertices.tobytes()).hexdigest())
        if not np.isclose(measured_mass, r['mass'], rtol=1e-5, atol=1e-5):
            raise ValueError(f'Mass mismatch {measured_mass} != {r["mass"]}')
        rgb = [np.empty((count, RES, RES, 3), dtype=np.uint8) for _ in cams]
        masks = [np.empty((count, RES, RES), dtype=np.uint8) for _ in cams]
        position, velocity, quaternion, angular = [], [], [], []
        for f in range(count):
            t = time.perf_counter()
            for i, cam in enumerate(cams):
                rendered = cam.render(rgb=True, depth=False, segmentation=True, colorize_seg=False, normal=False)
                rgb[i][f] = arr(rendered[0]).astype(np.uint8)
                masks[i][f] = (arr(rendered[2]) == segid).astype(np.uint8)
            timings['render_s'] += time.perf_counter() - t
            position.append(arr(target.get_pos()).copy())
            velocity.append(arr(target.get_vel()).copy())
            quaternion.append(arr(target.get_quat()).copy())
            angular.append(arr(target.get_ang()).copy())
            if f + 1 != count:
                t = time.perf_counter()
                for _ in range(8):
                    target.control_dofs_force([0.] * 6)
                    scene.step()
                timings['step_s'] += time.perf_counter() - t
        p, v, q, w = map(np.asarray, (position, velocity, quaternion, angular))
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        t = time.perf_counter()
        save_npz(outputs[0] / 'states.npz', position=p, velocity=v, quaternion=q, angular_velocity=w,
                 time=np.arange(count) / FPS, wall_contact=np.zeros(count, bool),
                 force_frame_start=np.zeros((count, 3)))
        state_sha = sha(outputs[0] / 'states.npz')
        for i, (out, cam_meta) in enumerate(zip(outputs, r['cameras'])):
            if i:
                shutil.copyfile(outputs[0] / 'states.npz', out / 'states.npz')
            save_npz(out / 'video.npz', rgb=rgb[i], target_mask=masks[i])
            margin = []
            for mask in masks[i]:
                yy, xx = np.nonzero(mask)
                margin.append(int(min(xx.min(), RES - 1 - xx.max(), yy.min(), RES - 1 - yy.max())) if len(xx) else -1)
            meta = dict(r, **{k: cam_meta[k] for k in ('episode_id', 'camera', 'set')},
                        camera_config=cam_meta['config'], state_sha=state_sha, video_sha=sha(out / 'video.npz'),
                        frames=count, render_input_sha=fingerprint,
                        measured_mass=measured_mass, target_mass=r['mass'],
                        max_tilt_deg=float(tilt.max()), max_abs_omega=float(np.abs(w).max()),
                        min_mask_pixels=int(masks[i].sum((1, 2)).min()), min_border_margin=min(margin),
                        collision_kind=g_kind(r), collision_geometry=r['geometry'],
                        native_collision=native_collision, visual_geometry=visual_geometry,
                        visual_route='reference_primitive' if primitive_visual else 'primitive_collision_UV_visual_only',
                        renderer_surface='explicit_trimesh_PBR', ior_effective=False,
                        renderer_backend=timings['renderer_backend'], egl_binding_proof=binding_proof)
            dump(out / 'physics_complete.json', meta)
            complete.append((out, meta))
        timings['write_s'] = time.perf_counter() - t
    finally:
        t = time.perf_counter()
        if scene is not None:
            scene.destroy()
        gc.collect()
        timings['destroy_s'] = time.perf_counter() - t
        timings['elapsed_s'] = time.perf_counter() - start
        timings.update(sampler.stop())
        timings['process_rss_lifetime_peak_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        dump(data / '_timings' / (r['trajectory_id'] + '.json'), timings)
    for out, meta in complete:
        meta['timing'] = timings
        dump(out / 'physics_complete.json', meta)
        dump(out / 'episode_complete.json', meta)
    return timings


def g_kind(r):
    return 'BOX' if r['geometry']['kind'] == 'box' else 'CYLINDER'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--data', required=True, help='Root containing orig/yaw35/elev15/box/cylinder episode sets')
    ap.add_argument('--assets-root', default='', help='Relative asset paths resolve here; defaults to plan parent')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default='', help='Comma separated trajectory IDs or any episode IDs')
    ap.add_argument('--trial-only', action='store_true')
    ap.add_argument('--frames', type=int, default=0, help='Probe override; normal=65, candidates=33')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--primitive-visual', action='store_true', help='Reference primitive visual for optional control probes')
    ap.add_argument('--timing-jsonl', default='')
    a = ap.parse_args()
    k, n = map(int, a.shard.split('/'))
    if not 0 <= k < n or a.limit < 0 or a.frames < 0:
        ap.error('require 0 <= shard k < n, limit >= 0, frames >= 0')
    rows = json.loads(Path(a.plan).read_text())
    if isinstance(rows, dict):
        rows = rows['rows']
    if a.trial_only:
        rows = [r for r in rows if r.get('trial')]
    if a.ids:
        keep = {item.strip() for item in a.ids.split(',') if item.strip()}
        known = {r['trajectory_id'] for r in rows} | {c['episode_id'] for r in rows for c in r['cameras']}
        missing = keep - known
        if missing:
            ap.error('Unknown or filtered IDs: ' + ','.join(sorted(missing)))
        rows = [r for r in rows if r['trajectory_id'] in keep or
                any(c['episode_id'] in keep for c in r['cameras'])]
    rows = rows[k::n]
    if a.limit:
        rows = rows[:a.limit]
    if socket.gethostname().split('.')[0] != os.environ.get('RUN_NODE', socket.gethostname().split('.')[0]):
        raise SystemExit('NOT_<node>: Genesis import/render blocked before initialization')
    import genesis as gs
    import torch
    torch.set_num_threads(2)
    init_start = time.perf_counter()
    gs.init(backend=gs.gpu, precision='32', logging_level='warning', seed=2026110901)
    init_s = time.perf_counter() - init_start
    from renderer_probe import bind_egl_to_current_cuda
    egl_binding_proof = bind_egl_to_current_cuda()
    print('EGL_BINDING_OK ' + json.dumps(egl_binding_proof), flush=True)
    dump(Path(a.data) / '_process' / f'{os.getpid()}.json',
         dict(pid=os.getpid(), hostname=socket.gethostname(), genesis_init_s=init_s,
              egl_binding_proof=egl_binding_proof,
              note='First scene may include kernel compilation; benchmark warmed subsequent scenes separately'))
    asset_root = Path(a.assets_root) if a.assets_root else Path(a.plan).resolve().parent
    t0, done = time.perf_counter(), 0
    for i, r in enumerate(rows):
        timing = generate_one(gs, r, Path(a.data), asset_root, a.frames, a.force, a.primitive_visual,
                              binding_proof=egl_binding_proof)
        if timing is not None:
            done += 1
            if a.timing_jsonl:
                path = Path(a.timing_jsonl)
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.write(fd, (json.dumps(timing) + '\n').encode())
                finally:
                    os.close(fd)
        print(json.dumps(dict(index=i + 1, selected=len(rows), generated=done,
                              trajectory_id=r['trajectory_id'], skipped=timing is None,
                              elapsed_s=round(time.perf_counter() - t0, 3))), flush=True)
    print('GEN_DONE', len(rows), done, round(time.perf_counter() - t0, 3), flush=True)


if __name__ == '__main__':
    main()
