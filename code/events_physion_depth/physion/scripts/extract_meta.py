"""Extract per-trial metadata/labels from Physion++ pkl files (restricted unpickler).
Usage (cwd must contain no .py):  python -I extract_meta.py <split: readout|test> <split_root> <out_dir> [--workers N] [--limit N]
Writes <out_dir>/<split>/<uid>.npz (target/all-object velocities & positions, masses) and <out_dir>/<split>_meta.parquet.
uid = <scenario_dir>__<subdir>__<NNNN> (scenario_dir includes -copy0/1 for test)."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import safe_pkl


def s(x):
    return x.decode() if isinstance(x, bytes) else x


def target_color(st, ti, target_obi):
    if ti >= 0:
        return np.asarray(st['video_object_segmentation_colors'], np.float64)[ti]
    c = np.asarray(st.get('video_obi_object_segmentation_colors', []), np.float64)
    return c[target_obi][:3] if c.ndim == 2 and len(c) > target_obi else np.full(3, np.nan)


def one(args):
    pkl, root, split, out_dir = args
    rel = os.path.relpath(pkl, root)
    scen_dir, sub, fname = rel.split(os.sep)
    num = fname[:-4]
    uid = f'{scen_dir}__{sub}__{num}'
    p = safe_pkl.load(pkl)
    st = p['static']; fr = p['frames']; keys = sorted(fr)
    assert keys == [f'{i:04d}' for i in range(len(keys))], uid
    oids = [int(i) for i in st['object_ids']]
    tid = int(st['target_id'])
    obi_ids = [int(i) for i in np.atleast_1d(st.get('obi_object_ids', []))]
    if tid in oids:
        ti, target_obi = oids.index(tid), -1
    else:
        ti, target_obi = -1, obi_ids.index(tid)
    zi = oids.index(int(st['zone_id'])) if 'zone_id' in st and int(st['zone_id']) in oids else -1
    pi = oids.index(int(st['probe_id'])) if 'probe_id' in st and int(st['probe_id']) in oids else -1
    vel = np.stack([fr[k]['objects']['velocities'] for k in keys]).astype(np.float32)
    pos = np.stack([fr[k]['objects']['positions'] for k in keys]).astype(np.float32)
    if ti >= 0:
        tvel, tpos = vel[:, ti], pos[:, ti]
    else:
        tvel = np.zeros((len(keys), 3), np.float32); tpos = np.full((len(keys), 3), np.nan, np.float32)
        for i, k in enumerate(keys):
            pv = fr[k]['objects'].get('particles_velocities', {}).get(str(tid))
            pp = fr[k]['objects'].get('particles_positions', {}).get(str(tid))
            if pv is not None and len(pv):
                tvel[i] = np.asarray(pv, np.float64).mean(0); tpos[i] = np.asarray(pp, np.float64).mean(0)
    contact = np.array([bool(fr[k]['labels'].get('target_contacting_zone', False)) for k in keys])
    mass = np.asarray(st['mass'], dtype=np.float64)
    st0 = p.get('static0', {})
    mass0 = np.asarray(st0['mass'], dtype=np.float64) if 'mass' in st0 else np.full_like(mass, np.nan)
    sfp = int(st['start_frame_for_prediction'])
    ac = int(st.get('start_frame_after_curtain', 0)); clip = int(st.get('start_frame_of_the_clip', 0))
    sp = np.linalg.norm(tvel, axis=1)
    def mean_range(a, b):
        return float(sp[a:b].mean()) if b > a else float('nan')
    rec = dict(uid=uid, split=split, scenario_dir=scen_dir, scenario=scen_dir.replace('_pp', '').split('-copy')[0],
               copy=(scen_dir.split('-copy')[1] if '-copy' in scen_dir else ''), subdir=sub, num=num,
               stimulus_name=s(st.get('stimulus_name', b'')), n_frames=len(keys), sfp=sfp,
               start_after_curtain=ac, clip_start=clip,
               label=bool(st['does_target_contact_zone']), any_contact_frames=int(contact.sum()),
               first_contact=int(np.flatnonzero(contact)[0]) if contact.any() else -1,
               target_idx=ti, target_obi=target_obi, target_id=tid, zone_idx=zi, probe_idx=pi, n_obj=len(oids),
               target_name=s(st['model_names'][ti]) if ti >= 0 else 'obi_' + s(np.atleast_1d(st.get('obi_object_type', [b'?']))[target_obi] if np.ndim(st.get('obi_object_type')) else st.get('obi_object_type', b'?')),
               target_mass=float(mass[ti]) if ti >= 0 else float('nan'), target_mass0=float(mass0[ti]) if 0 <= ti < len(mass0) else float('nan'),
               star_mass=float(st['star_mass']) if 'star_mass' in st else float('nan'),
               star_type=str([s(x) for x in np.atleast_1d(st.get('star_type', b''))]),
               probe_mass=float(mass[pi]) if pi >= 0 else float('nan'),
               target_bounciness=float(np.asarray(st['bounciness'])[ti]) if 'bounciness' in st and ti >= 0 else float('nan'),
               target_dyn_friction=float(np.asarray(st['dynamic_friction'])[ti]) if 'dynamic_friction' in st and ti >= 0 else float('nan'),
               star_deform=float(st['star_deform']) if 'star_deform' in st and np.ndim(st['star_deform']) == 0 else float('nan'),
               use_obi=bool(st.get('use_obi', False)),
               speed_mean_obs=mean_range(0, sfp), speed_mean_postclip=mean_range(clip, sfp),
               speed_mean_postcurtain=mean_range(clip + ac, sfp), speed_max_obs=float(sp[:sfp].max()),
               target_seg_color=json.dumps(target_color(st, ti, target_obi).tolist()),
               first_target_contact_zone_frame=int(st.get('first_target_contact_zone_frame', -1)),
               masses_json=json.dumps(mass.tolist()), names_json=json.dumps([s(x) for x in st['model_names']]))
    np.savez_compressed(os.path.join(out_dir, split, uid + '.npz'), vel=vel, pos=pos, target_vel=tvel, target_pos=tpos, contact=contact,
                        mass=mass, mass0=mass0, target_idx=ti, sfp=sfp,
                        seg_colors=np.asarray(st['video_object_segmentation_colors'], dtype=np.uint8),
                        target_seg_color=target_color(st, ti, target_obi))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split'); ap.add_argument('root'); ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, a.split), exist_ok=True)
    pkls = []
    for dp, dn, fn in os.walk(a.root):
        dn.sort()
        pkls += [os.path.join(dp, f) for f in sorted(fn) if f.endswith('.pkl') and f[:4].isdigit()]
    if a.limit: pkls = pkls[:a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(one, [(p, a.root, a.split, a.out) for p in pkls], chunksize=4))
    import pandas as pd
    df = pd.DataFrame(recs)
    df.to_parquet(os.path.join(a.out, f'{a.split}_meta.parquet'))
    print(a.split, len(df), 'trials;', df.groupby('scenario').size().to_dict())

if __name__ == '__main__':
    main()
