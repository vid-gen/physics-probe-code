#!/usr/bin/env python3
"""CPU-only, fail-closed audit of material episodes and paired simulation plans.

Stop frame is the first frame whose horizontal speed and every later frame's
speed are <= --stop-speed (m/s). A null stop frame means still moving at end.
Quaternions use Genesis' wxyz convention. No Genesis import or GPU is needed.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

MATERIALS = ('metal', 'wood', 'plastic', 'rubber', 'glass', 'stone')


def load_plan(path, all_rows=False):
    raw = json.loads(Path(path).read_text())
    rows = raw if isinstance(raw, list) else raw.get('rows', raw.get('simulations', raw.get('plan')))
    if not isinstance(rows, list):
        raise ValueError('plan must be a list or contain rows/simulations/plan list')
    if not all_rows and any('trial' in r for r in rows):
        rows = [r for r in rows if r.get('trial')]
    return rows


def cameras(row):
    cams = row.get('cameras')
    if cams:
        for cam in cams:
            if isinstance(cam, str):
                raise ValueError('camera records must contain set and episode_id')
            yield cam
    else:
        yield {k: row[k] for k in ('camera', 'set', 'episode_id') if k in row}


def same_states(paths):
    """Compare state arrays across camera views of the same simulation."""
    if len(paths) != 3:
        return False
    try:
        with Path(paths[0]).open('rb') as stream, np.load(stream, allow_pickle=False) as source:
            reference = {key: source[key] for key in source.files}
        for path in paths[1:]:
            with Path(path).open('rb') as stream, np.load(stream, allow_pickle=False) as other:
                if set(other.files) != set(reference):
                    return False
                for key, value in reference.items():
                    if value.dtype != other[key].dtype or not np.array_equal(value, other[key]):
                        return False
    except (OSError, ValueError, EOFError, BadZipFile):
        return False
    return True


def episode_dir(data, cam):
    return Path(data) / cam['set'] / cam['episode_id']


def _state(states, name, aliases=()):
    for key in (name,) + aliases:
        if key in states:
            return np.asarray(states[key], dtype=np.float64)
    raise ValueError('missing states key: ' + name)


def _fail(report, message):
    report['failures'].append(message)


def audit_episode(row, cam, data, args):
    result = {k: row.get(k) for k in ('trajectory_id', 'design', 'group', 'material', 'color_family', 'shape', 'candidate_id')}
    result.update({k: cam.get(k) for k in ('episode_id', 'set', 'camera')})
    result.update(failures=[], warnings=[])
    directory = episode_dir(data, cam)
    result['path'] = str(directory)
    missing = [name for name in ('video.npz', 'states.npz', 'physics_complete.json', 'episode_complete.json') if not (directory / name).is_file()]
    if missing:
        _fail(result, 'missing files: ' + ', '.join(missing))
        result['passed'] = False
        return result
    try:
        physics = json.loads((directory / 'physics_complete.json').read_text())
        completion = json.loads((directory / 'episode_complete.json').read_text())
        frames = args.frames or int(row.get('frames', 65))
        result['expected_frames'] = frames
        with np.load(directory / 'video.npz', allow_pickle=False) as video:
            rgb = video['rgb']
            mask = video['target_mask']
            result.update(rgb_shape=list(rgb.shape), rgb_dtype=str(rgb.dtype), mask_shape=list(mask.shape), mask_dtype=str(mask.dtype))
            if rgb.shape != (frames, args.resolution, args.resolution, 3) or rgb.dtype != np.uint8:
                _fail(result, 'rgb requires uint8 (%d,%d,%d,3)' % (frames, args.resolution, args.resolution))
            if mask.shape != (frames, args.resolution, args.resolution) or mask.dtype != np.uint8:
                _fail(result, 'target_mask requires uint8 (%d,%d,%d)' % (frames, args.resolution, args.resolution))
            if mask.ndim == 3 and mask.shape[0] > 0:
                if not np.isin(mask, [0, 1]).all():
                    _fail(result, 'target_mask is not binary 0/1')
                counts = np.count_nonzero(mask, axis=(1, 2))
                margins = []
                for m in mask:
                    yy, xx = np.nonzero(m)
                    margins.append(int(min(xx.min(), m.shape[1] - 1 - xx.max(), yy.min(), m.shape[0] - 1 - yy.max())) if len(xx) else -1)
                result.update(min_mask_pixels=int(counts.min()), min_border_margin=int(min(margins)))
                if result['min_mask_pixels'] < args.min_mask_pixels:
                    _fail(result, 'mask pixel count below threshold')
                if result['min_border_margin'] < args.min_margin:
                    _fail(result, 'mask border margin below threshold')
            del rgb, mask
        with np.load(directory / 'states.npz', allow_pickle=False) as states:
            p = _state(states, 'position', ('positions', 'pos'))
            v = _state(states, 'velocity', ('linear_velocity', 'vel'))
            q = _state(states, 'quaternion', ('quat',))
            w = _state(states, 'angular_velocity', ('omega', 'ang'))
            state_valid = True
            for name, value, dims in [('position', p, 3), ('velocity', v, 3), ('quaternion', q, 4), ('angular_velocity', w, 3)]:
                if value.shape != (frames, dims):
                    state_valid = False
                    _fail(result, '%s shape %s expected (%d,%d)' % (name, value.shape, frames, dims))
                if not np.isfinite(value).all():
                    state_valid = False
                    _fail(result, name + ' contains non-finite values')
            if not state_valid:
                raise ValueError('cannot compute motion metrics from invalid states')
            if p.ndim == 2 and p.shape[0] >= 33:
                result['displacement_first32_m'] = float(np.linalg.norm(p[32, :2] - p[0, :2]))
                if not result['displacement_first32_m'] > args.min_displacement:
                    _fail(result, 'first32 displacement must exceed threshold')
            else:
                _fail(result, 'not enough positions for frame0 to frame32 displacement')
            if v.ndim == 2 and v.shape[1] >= 2:
                speed = np.linalg.norm(v[:, :2], axis=1)
                quiet = speed <= args.stop_speed
                sustained = np.logical_and.accumulate(quiet[::-1])[::-1]
                found = np.flatnonzero(sustained)
                result.update(stop_frame=int(found[0]) if len(found) else None, final_horizontal_speed_m_s=float(speed[-1]), stop_speed_threshold_m_s=args.stop_speed)
            if q.ndim == 2 and q.shape[1] == 4:
                norms = np.linalg.norm(q, axis=1)
                if not np.allclose(norms, 1., atol=1e-3):
                    _fail(result, 'quaternions not unit length')
                q = q / np.maximum(norms[:, None], 1e-30)
                tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))
                result['max_tilt_deg'] = float(np.max(tilt))
                if result['max_tilt_deg'] > args.max_tilt_deg:
                    _fail(result, 'tilt exceeds threshold')
            if w.ndim == 2 and w.shape[1] == 3:
                result['max_angular_velocity_rad_s'] = float(np.linalg.norm(w, axis=1).max())
                result['max_abs_omega_component_rad_s'] = float(np.abs(w).max())
                if result['max_angular_velocity_rad_s'] > args.max_angular_velocity:
                    _fail(result, 'angular velocity exceeds threshold')
        expected_mass = float(row['mass'])
        measured = physics.get('measured_mass')
        result.update(expected_mass_kg=expected_mass if np.isfinite(expected_mass) else None, measured_mass_kg=float(measured) if measured is not None and np.isfinite(float(measured)) else None)
        if measured is not None and np.isfinite(float(measured)) and np.isfinite(expected_mass) and expected_mass > 0:
            result['mass_relative_error'] = abs(float(measured) - expected_mass) / expected_mass
        else:
            result['mass_relative_error'] = None
        if measured is None or not np.isfinite(float(measured)) or not np.isclose(float(measured), expected_mass, rtol=args.mass_rtol, atol=args.mass_atol):
            _fail(result, 'missing or mismatched measured mass')
        for key in ('episode_id', 'camera', 'set'):
            if key in completion and key in cam and completion[key] != cam[key]:
                _fail(result, 'completion differs from plan: ' + key)
    except Exception as exc:
        _fail(result, '%s: %s' % (type(exc).__name__, exc))
    result['passed'] = not result['failures']
    return result


def plan_integrity(rows):
    failures = []
    seen = set()
    paired = {}
    for row in rows:
        for cam in cameras(row):
            ep = (cam.get('set'), cam.get('episode_id'))
            if not all(ep):
                failures.append('missing set/episode_id in camera: ' + str(cam))
            if ep in seen:
                failures.append('duplicate episode: ' + str(ep))
            seen.add(ep)
        if str(row.get('design')).upper() == 'A':
            names = [c.get('camera') for c in cameras(row)]
            if sorted(names) != ['camera_a', 'elev15', 'yaw35']:
                failures.append('A trajectory %s requires camera_a/yaw35/elev15 exactly once' % row.get('trajectory_id'))
        if str(row.get('design')).upper() == 'B':
            paired.setdefault((row.get('group'), row.get('material')), []).append(row)
    fields = ('friction', 'density', 'mass', 'speed', 'direction', 'start', 'color_family', 'color_rgb')
    for key, pair in paired.items():
        by_shape = {str(r.get('shape', r.get('geometry', ''))).lower(): r for r in pair}
        if 'cube' in by_shape and 'box' not in by_shape:
            by_shape['box'] = by_shape.pop('cube')
        if len(pair) != 2 or set(by_shape) != {'box', 'cylinder'}:
            failures.append('B pair %s requires exactly box and cylinder rows' % (key,))
            continue
        for field in fields:
            if field not in by_shape['box'] or field not in by_shape['cylinder']:
                failures.append('B pair %s missing field %s' % (key, field))
            elif by_shape['box'][field] != by_shape['cylinder'][field]:
                failures.append('B pair %s differs in %s' % (key, field))
    return failures



def aggregate_records(records, multiview):
    """Aggregate only measured finite metrics; coverage makes omissions explicit."""
    specs = {
        'min_mask_pixels': ('min_mask_pixels', min),
        'min_border_margin': ('min_border_margin', min),
        'min_displacement_first32_m': ('displacement_first32_m', min),
        'max_tilt_deg': ('max_tilt_deg', max),
        'max_angular_velocity_rad_s': ('max_angular_velocity_rad_s', max),
        'max_mass_relative_error': ('mass_relative_error', max),
    }
    aggregate, coverage = {}, {}
    for output, (source, reduce) in specs.items():
        values = [r[source] for r in records if r.get(source) is not None and np.isfinite(r[source])]
        aggregate[output] = reduce(values) if values else None
        coverage[output] = len(values)
    counts = {}
    for field in ('set', 'material'):
        grouped = {}
        for rec in records:
            group = grouped.setdefault(str(rec.get(field)), dict(episodes=0, passed=0, failed=0))
            group['episodes'] += 1
            group['passed' if rec['passed'] else 'failed'] += 1
        counts['counts_by_' + field] = grouped
    return dict(aggregate=aggregate, aggregate_metric_episode_counts=coverage,
                A_trajectories=len(multiview),
                A_trajectories_states_identical=sum(multiview),
                A_trajectories_states_mismatch_or_missing=len(multiview) - sum(multiview), **counts)


def run(args):
    rows = load_plan(args.plan, args.all)
    records, plan_failures = [], plan_integrity(rows)
    multiview = []
    if not rows:
        plan_failures.append('no selected plan rows')
    for row in rows:
        sims = []
        for cam in cameras(row):
            rec = audit_episode(row, cam, args.data, args)
            records.append(rec)
            sims.append(rec)
        if str(row.get('design')).upper() == 'A':
            identical = same_states([Path(r['path']) / 'states.npz' for r in sims])
            multiview.append(identical)
            for rec in sims:
                rec['multiview_states_identical'] = identical
                if not identical:
                    _fail(rec, 'same A simulation cameras have different or missing state arrays')
                    rec['passed'] = False
    thresholds = {key: getattr(args, key) for key in ('resolution', 'frames', 'min_mask_pixels', 'min_margin', 'min_displacement', 'max_tilt_deg', 'max_angular_velocity', 'mass_rtol', 'mass_atol', 'stop_speed')}
    summary = dict(passed=bool(records) and not plan_failures and all(r['passed'] for r in records), plan=str(Path(args.plan).resolve()), data=str(Path(args.data).resolve()), selected_simulations=len(rows), episodes=len(records), passed_episodes=sum(r['passed'] for r in records), failed_episodes=sum(not r['passed'] for r in records), plan_failures=plan_failures, thresholds=thresholds, stop_frame_definition='first horizontal speed <= stop_speed at this and every later frame; null means no sustained stop', quaternion_order='wxyz')
    summary.update(aggregate_records(records, multiview))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'trial_audit.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in records))
    (out / 'trial_audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary['passed'] else 1


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True, help='directory for trial_audit.jsonl and trial_audit_summary.json')
    p.add_argument('--all', action='store_true', help='audit all rows instead of marked trial rows')
    p.add_argument('--frames', type=int, default=0, help='override expected frame count; 0 uses row.frames or65')
    p.add_argument('--resolution', type=int, default=384)
    p.add_argument('--min-mask-pixels', type=int, default=300)
    p.add_argument('--min-margin', type=int, default=10)
    p.add_argument('--min-displacement', type=float, default=.3)
    p.add_argument('--max-tilt-deg', type=float, default=1.)
    p.add_argument('--max-angular-velocity', type=float, default=.1)
    p.add_argument('--mass-rtol', type=float, default=1e-5)
    p.add_argument('--mass-atol', type=float, default=1e-5)
    p.add_argument('--stop-speed', type=float, default=.05)
    return p


if __name__ == '__main__':
    sys.exit(run(parser().parse_args()))
