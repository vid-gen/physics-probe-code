"""Export the Genesis main-set sample manifest (1,332 trajectories) from the locked manifest of the
original data package into an ID-level CSV plus a splits JSON.

Inputs : ${DATA_ROOT}/Genesis_controlled_package_20261009/04_index/locked_manifest.json
         (pass the actual file with --locked; the original package uses non-ASCII folder names)
Outputs: genesis_main_manifest.csv, genesis_main_splits.json
Machine-specific fields (absolute episode / feature paths) are dropped.
"""
import argparse, csv, json, os

DROP = {'episode_dir', 'l_feature'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--locked', required=True)
    ap.add_argument('--out', default=os.environ.get('OUTPUT_ROOT', '.'))
    a = ap.parse_args()
    rows = json.load(open(a.locked, encoding='utf-8'))
    keys = []
    for r in rows:
        for k in r:
            if k not in DROP and k not in keys:
                keys.append(k)
    first = ['episode_id', 'trajectory_id', 'task', 'group', 'branch', 'split_91801', 'split_91802', 'split_91803', 'source']
    keys = first + [k for k in keys if k not in first and k != 'splits']
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'genesis_main_manifest.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            out = []
            for k in keys:
                v = r.get(k, '')
                if isinstance(v, (list, dict)):
                    v = json.dumps(v)
                elif v is None:
                    v = ''
                out.append(repr(v) if isinstance(v, float) else v)
            w.writerow(out)
    splits = {s: {part: sorted(r['episode_id'] for r in rows if r['splits'][s] == part) for part in ('train', 'val', 'test')}
              for s in ('91801', '91802', '91803')}
    groups = {r['episode_id']: r['group'] for r in rows}
    json.dump(dict(seeds=[91801, 91802, 91803], unit='base-condition group (all branches of a group share one split)',
                   splits=splits, episode_to_group=groups), open(os.path.join(a.out, 'genesis_main_splits.json'), 'w'), indent=1)
    print(len(rows), 'rows,', len(keys), 'columns')

if __name__ == '__main__':
    main()
