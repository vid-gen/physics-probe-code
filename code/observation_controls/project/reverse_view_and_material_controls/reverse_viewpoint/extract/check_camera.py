"""Check new-camera videos against the original camera data.

Report frame count, resolution, dtype, fps, target-mask coverage, replay errors,
trajectory identity, labels, and split membership for yaw35 and elev15 views.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
sys.path.insert(0, str(ROOT / 'dinov3/core/src'))
from mass_probe.genesis import data as D

SUP = ROOT / 'genesis_extension_pack'
OUT = ROOT / 'reverse_view_and_material_controls/results/genesis_reverse_viewpoint/camera_check.json'
TASKS = ('mass', 'friction', 'kinematics')


cam = json.loads((SUP / '02_labels_and_splits/camera/samples.json').read_text(encoding='utf-8-sig'))
rows = [r for r in D.load_manifest(verify_sha=False) if r['task'] in TASKS]
rep = dict(n_rows=len(rows), per_view={}, problems=[])
for view in ('yaw35', 'elev15'):
    idx = {r['source_episode_id']: r for r in cam if r['view'] == view}
    st = dict(n=0, frames=set(), shape=set(), dtype=set(), mask_dtype=set(), fps=set(), prefix=set(), min_mask_px=10**9,
              orig_frames=set(), orig_shape=set(), replay_status=set(), max_pos_err=0.0, max_quat_err=0.0, min_border=10**9,
              orig_view_check_mae=0.0, cams=set())
    for r in rows:
        c = idx.get(r['episode_id'])
        if c is None:
            rep['problems'].append((view, r['episode_id'], 'missing')); continue
        sc = c['source_completion']
        b = sc.get('binding', sc)
        chk = dict(task=c['task'] == r['task'], traj=c['trajectory_id'] == r['trajectory_id'],
                   group=str(c['group_id']) == str(r['group']),
                   splits={str(k): v for k, v in c['splits'].items()} == {str(k): v for k, v in r['splits'].items()})
        for k in ('mass_log10', 'friction', 'vx', 'vy', 'speed_mean'):
            if k in c['labels'] and k in r and c['labels'][k] is not None:
                chk[f'label_{k}'] = abs(float(c['labels'][k]) - float(r[k])) < 1e-9
        p = SUP / '01_data/01_new_viewpoints' / view / r['episode_id'] / 'video.npz'
        bad = [k for k, v in chk.items() if not v]
        if bad:
            rep['problems'].append((view, r['episode_id'], bad))
        with np.load(p) as d:
            rgb, m = d['rgb'], d['target_mask']
            st['frames'].add(int(rgb.shape[0])); st['shape'].add(tuple(int(s) for s in rgb.shape[1:]))
            st['dtype'].add(str(rgb.dtype)); st['mask_dtype'].add(str(m.dtype))
            st['min_mask_px'] = min(st['min_mask_px'], int((m[:32] > 0).reshape(32, -1).sum(1).min()))
        with np.load(D.episode_dir(r) / 'video.npz') as d:
            st['orig_frames'].add(int(d['rgb'].shape[0])); st['orig_shape'].add(tuple(int(s) for s in d['rgb'].shape[1:]))
        st['replay_status'].add(sc.get('status') or f"visibility_passed={sc.get('visibility_passed')},no_sim_step={sc.get('no_simulation_step')}")
        st['max_pos_err'] = max(st['max_pos_err'], sc.get('position_max_error', sc.get('replay_pos_max_error')))
        st['max_quat_err'] = max(st['max_quat_err'], sc.get('quaternion_sign_equivalent_max_error', sc.get('replay_quat_max_error')))
        st['orig_view_check_mae'] = max(st['orig_view_check_mae'], max(x['rgb_mae'] for x in sc.get('original_view_checks', sc.get('replay_checks'))))
        st['min_border'] = min(st['min_border'], sc['visibility']['min_border_margin'] if 'visibility' in sc else sc['min_border_margin'])
        st['fps'].add(c['fps']); st['prefix'].add(c['prefix_frames'])
        st['cams'].add(json.dumps(dict(yaw=b['camera']['yaw_change_deg'], elev=b['camera']['elevation_change_deg'],
                                       fov=b['camera']['fov'], dist=round(b['camera']['distance'], 3))))
        st['n'] += 1
    rep['per_view'][view] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in st.items()}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep['per_view'], indent=1, default=str)[:3000])
print('problems', len(rep['problems']), rep['problems'][:5])
