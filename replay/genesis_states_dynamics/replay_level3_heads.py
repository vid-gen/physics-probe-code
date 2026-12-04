"""Level-3 replay: apply the released locked readout heads to freshly re-extracted features of a few
episodes and compare with the released per-sample predictions.

Feature files are those written by the released first-round pipeline (store.save_episode):
  <features_root>/<config_id>/e0/<episode_id>.npz with key 'ordered_target' of shape (n_axis, D).
Head application (released readout math): z = ((x - pp_mean) / pp_scale) @ components.T ;
  prediction = (z - mean) @ weight + intercept ; x = features at feature-axis index (summary.setting.layer - 1).
usage: python replay_level3_heads.py --features-root <OUTPUT_ROOT>/first_round/features/genesis --config dinov3_vitl16_frame --task mass --n 8
"""
import argparse, csv, json, os
import numpy as np
from prediction_files import prediction_file

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.abspath(os.path.join(HERE, '..', '..'))
A = 'genesis_states_dynamics'
SEEDS = [91801, 91802, 91803]
TARGETS = {'mass': ['mass_log10'], 'rotation': ['omega_mean', 'omega_signed_mean', 'omega_terminal', 'damping'],
           'force': ['force'], 'friction': ['speed_mean', 'friction'], 'gravity': ['position_z', 'acceleration_z', 'gravity']}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features-root', required=True)
    ap.add_argument('--config', default='dinov3_vitl16_frame')
    ap.add_argument('--task', default='mass')
    ap.add_argument('--n', type=int, default=8)
    a = ap.parse_args()
    man = [r for r in csv.DictReader(open(f'{REL}/manifests/{A}/genesis_main_manifest.csv')) if r['task'] == a.task][:a.n]
    pred = {}
    for r in csv.DictReader(open(prediction_file(f'{REL}/predictions/{A}', 'states'))):
        if r['config_id'] == a.config and r['task'] == a.task:
            pred[(r['target'], int(r['partition_seed']), r['episode_id'])] = float(r['prediction'])
    rows, errs = [], []
    for tgt in TARGETS[a.task]:
        for s in SEEDS:
            d = f'{REL}/readouts/{A}/table3_table14_first_round/{a.config}/{a.task}_{s}_pca16_ordered_target/{tgt}'
            h = np.load(f'{d}/locked_head.npz'); sj = json.load(open(f'{d}/summary.json'))
            li = sj['setting']['layer'] - 1
            for e in man:
                f = os.path.join(a.features_root, a.config, 'e0', e['episode_id'] + '.npz')
                if not os.path.exists(f): continue
                with np.load(f) as z: x = z['ordered_target'][li].astype(np.float64)
                zz = (x - h['pp_mean']) / h['pp_scale']
                if h['components'].size: zz = zz @ h['components'].T
                p = float((zz - h['mean']) @ h['weight'] + h['intercept'])
                q = pred[(tgt, s, e['episode_id'])]
                errs.append(abs(p - q)); rows.append([a.config, a.task, tgt, s, e['episode_id'], li, p, q, abs(p - q)])
    out = f'{HERE}/replay_level3_{a.config}_{a.task}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['config_id', 'task', 'target', 'partition_seed', 'episode_id', 'feature_axis_index', 'replay_prediction', 'released_prediction', 'abs_err'])
        w.writerows(rows)
    print(f'{len(rows)} head applications, max abs err {max(errs) if errs else float("nan"):.3e}, median {np.median(errs) if errs else float("nan"):.3e} -> {out}')

if __name__ == '__main__':
    main()
