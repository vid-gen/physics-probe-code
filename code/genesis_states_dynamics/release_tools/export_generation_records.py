"""Export per-episode generation records (simulator hashes, measured mass, camera, first contact) and the
simulator state trajectories (states.npz) of the Genesis main set into two compact files.
Videos (raw.mp4 / video.npz) are NOT exported.
usage: python export_generation_records.py --package <dir of the original Genesis data package> --manifest genesis_main_manifest.csv --out <dir>
"""
import argparse, csv, json, os
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', required=True)
    ap.add_argument('--data-subdir', default='01_数据')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    recs, states = [], {}
    keys_p = ['trajectory_sha', 'normalized_trajectory_sha', 'state_sha', 'first_contact_time', 'measured_mass', 'frames']
    keys_e = ['video_sha', 'first_rgb_sha', 'min_mask_pixels', 'min_border_margin']
    for r in rows:
        d = os.path.join(a.package, a.data_subdir, r['task'], r['episode_id'])
        p = json.load(open(os.path.join(d, 'physics_complete.json')))
        e = json.load(open(os.path.join(d, 'episode_complete.json')))
        rec = dict(episode_id=r['episode_id'], trajectory_id=r['trajectory_id'], task=r['task'])
        rec.update({k: p.get(k) for k in keys_p}); rec.update({k: e.get(k) for k in keys_e})
        rec['camera_config'] = json.dumps(e.get('camera_config'))
        recs.append(rec)
        with np.load(os.path.join(d, 'states.npz')) as z:
            for k in z.files:
                states[f"{r['episode_id']}/{k}"] = z[k]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'genesis_main_generation_records.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    np.savez_compressed(os.path.join(a.out, 'genesis_main_simulator_states.npz'), **states)
    print(len(recs), 'episodes,', len(states), 'state arrays')

if __name__ == '__main__':
    main()
