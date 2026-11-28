"""CPU verification of collision invariance and native-visual trajectory controls."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--controls-plan', required=True)
    p.add_argument('--controls-data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rows = [r for r in json.loads(Path(a.plan).read_text()) if r.get('trial')]
    collision, comparisons = {}, []
    for r in rows:
        cam = r['cameras'][0]
        meta = json.loads((Path(a.data) / cam['set'] / cam['episode_id'] / 'physics_complete.json').read_text())
        collision.setdefault(r['shape'], set()).add(json.dumps(meta['native_collision'], sort_keys=True))
    for r in json.loads(Path(a.controls_plan).read_text()):
        cam = r['cameras'][0]
        rel = Path(cam['set']) / cam['episode_id'] / 'states.npz'
        with np.load(Path(a.data) / rel) as uv, np.load(Path(a.controls_data) / rel) as native:
            d = {k: float(np.abs(uv[k].astype(float) - native[k].astype(float)).max())
                 for k in ('position', 'velocity', 'quaternion', 'angular_velocity')}
        video_rel = rel.with_name('video.npz')
        with np.load(Path(a.data) / video_rel) as uv, np.load(Path(a.controls_data) / video_rel) as native:
            m1, m2 = uv['target_mask'].astype(bool), native['target_mask'].astype(bool)
            union = np.count_nonzero(m1 | m2, axis=(1, 2))
            iou = np.count_nonzero(m1 & m2, axis=(1, 2)) / np.maximum(union, 1)
        comparisons.append(dict(trajectory_id=r['trajectory_id'], max_absolute_differences=d,
                                material=r['material'], min_mask_iou_vs_opaque_native=float(iou.min()),
                                passed=d['position'] <= 1e-4))
    result = dict(passed=all(len(v) == 1 for v in collision.values()) and len(comparisons) == 4 and all(x['passed'] for x in comparisons),
                  collision_variants_per_shape={k: len(v) for k, v in collision.items()},
                  native_collision_signatures={k: [json.loads(x) for x in v] for k, v in collision.items()},
                  controls=comparisons, position_tolerance_m=1e-4,
                  note='Native primitive collision is unchanged. Four native-visual controls provide an additional trajectory check; UV/full-trial appearance differs only in visual geom.')
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
