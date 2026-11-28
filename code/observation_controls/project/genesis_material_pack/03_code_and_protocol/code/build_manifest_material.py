#!/usr/bin/env python3
"""Build checked material labels with the Python standard library (CPU only).

Full release (all 864 simulations and 1440 videos are required by default)::
    python build_manifest_material.py --plan ../plan_material.json \
        --data /path/to/package/01_data --out /path/to/package/02_labels_and_splits

Trial validation must explicitly use --allow-subset and a subset plan. This flag
relaxes release totals only: every listed simulation, all its cameras, all six
materials in each selected group, and both B shapes remain mandatory. Missing
files are never skipped. It does not mark a trial as a complete release.

CSV uses dotted paths to flatten dicts/lists losslessly, e.g. splits.91801,
surface.roughness, color_rgb.0, start.0. The JSON manifest has only the contract
fields below. Split counts use (design, group) as the unit; group numbers from
different designs are independent. No Genesis, NumPy, torch or GPU is imported.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import os
import struct
import sys
import tempfile
import zipfile


MATERIALS = ('metal', 'wood', 'plastic', 'rubber', 'glass', 'stone')
SEEDS = ('91801', '91802', '91803')
PARTITIONS = ('train', 'val', 'test')
SETS = ('orig', 'yaw35', 'elev15', 'box', 'cylinder')
FIELDS = ('episode_id', 'trajectory_id', 'design', 'set', 'shape', 'camera',
          'group', 'material', 'material_idx', 'color_family', 'color_rgb',
          'surface', 'density', 'mass', 'friction', 'speed', 'direction', 'start',
          'splits', 'video_sha', 'state_sha', 'frames', 'fps', 'prefix_frames')
FILE_NAMES = ('video.npz', 'states.npz', 'physics_complete.json',
              'episode_complete.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def reject_constant(value):
        raise ValueError('non-finite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      parse_constant=reject_constant)


def sha256(path):
    """Hash bounded-size blocks and reject files changed while being read."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        before = os.fstat(handle.fileno())
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        after = os.fstat(handle.fileno())
    current = Path(path).stat()
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    require(signature(before) == signature(after) == signature(current),
            'file changed while hashing: ' + str(path))
    return digest.hexdigest()


def npy_header(archive, name):
    """Read NPY metadata only; large RGB arrays are never materialized."""
    with archive.open(name + '.npy') as handle:
        require(handle.read(6) == b'\x93NUMPY', 'invalid NPY magic: ' + name)
        version = handle.read(2)
        require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'),
                'unsupported NPY version: ' + repr(version))
        size = 2 if version[0] == 1 else 4
        raw_size = handle.read(size)
        require(len(raw_size) == size, 'truncated NPY header: ' + name)
        length = struct.unpack('<H' if size == 2 else '<I', raw_size)[0]
        require(length <= 1024 * 1024, 'oversized NPY header: ' + name)
        header = ast.literal_eval(handle.read(length).decode(
            'utf-8' if version[0] == 3 else 'latin1'))
        require(isinstance(header, dict), 'invalid NPY header: ' + name)
        return header


def validate_npz(directory):
    with zipfile.ZipFile(directory / 'video.npz') as archive:
        for name, shape in (('rgb', (65, 384, 384, 3)),
                            ('target_mask', (65, 384, 384))):
            header = npy_header(archive, name)
            require(header.get('shape') == shape and header.get('descr') == '|u1',
                    '%s: %s requires uint8 %s' % (directory, name, shape))
    with zipfile.ZipFile(directory / 'states.npz') as archive:
        for name, dimensions in (('position', 3), ('velocity', 3),
                                  ('quaternion', 4), ('angular_velocity', 3)):
            header = npy_header(archive, name)
            require(header.get('shape') == (65, dimensions),
                    '%s: %s requires shape (65,%d)' % (directory, name, dimensions))


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_row(row):
    require(isinstance(row, dict), 'plan simulation must be an object')
    label = str(row.get('trajectory_id', '<missing trajectory>'))
    missing = set(FIELDS) - {'episode_id', 'camera', 'set', 'video_sha', 'state_sha'} - set(row)
    require(not missing, '%s: missing fields %s' % (label, sorted(missing)))
    require(isinstance(row['trajectory_id'], str) and row['trajectory_id'], 'empty trajectory_id')
    require(row['design'] in ('A', 'B'), label + ': design must be A or B')
    require(type(row['group']) is int and row['group'] >= 0, label + ': group must be a nonnegative integer')
    require(row['material'] in MATERIALS, label + ': invalid material')
    require(type(row['material_idx']) is int and
            row['material_idx'] == MATERIALS.index(row['material']), label + ': material_idx disagrees with class order')
    require(row['shape'] in ('box', 'cylinder'), label + ': invalid shape')
    require(row['color_family'] in ('F0', 'F1', 'F2', 'F3'), label + ': invalid color_family')
    for name in ('start', 'color_rgb'):
        value = row[name]
        require(isinstance(value, list) and len(value) == 3 and all(map(finite_number, value)),
                label + ': ' + name + ' must have three finite numbers')
    require(all(0 <= value <= 1 for value in row['color_rgb']), label + ': color_rgb outside [0,1]')
    require(isinstance(row['surface'], dict) and bool(row['surface']), label + ': surface must be nonempty object')
    require(row['frames'] == 65 and row['fps'] == 32 and row['prefix_frames'] == 33,
            label + ': expected frames=65, fps=32, prefix_frames=33')
    for name in ('density', 'mass', 'friction', 'speed', 'direction'):
        require(finite_number(row[name]), label + ': non-finite ' + name)
    require(row['mass'] > 0 and row['density'] > 0 and row['speed'] > 0 and row['friction'] >= 0,
            label + ': invalid physical parameter range')
    require(isinstance(row['splits'], dict) and set(row['splits']) == set(SEEDS) and
            all(value in PARTITIONS for value in row['splits'].values()),
            label + ': splits must assign train/val/test for exactly ' + ','.join(SEEDS))
    for seed in SEEDS:
        require(row.get('split_' + seed, row['splits'][seed]) == row['splits'][seed],
                label + ': conflicting split alias ' + seed)
    cams = row.get('cameras')
    require(isinstance(cams, list) and all(isinstance(c, dict) for c in cams), label + ': cameras must be objects')
    expected = {('orig', 'camera_a'), ('yaw35', 'yaw35'), ('elev15', 'elev15')} if row['design'] == 'A' else {(row['shape'], 'camera_a')}
    require(len(cams) == len(expected) and {(c.get('set'), c.get('camera')) for c in cams} == expected,
            label + ': camera/set coverage does not match design')
    require(row['design'] != 'A' or row['shape'] == 'box', label + ': design A must use box')
    for cam in cams:
        require(isinstance(cam.get('episode_id'), str) and cam['episode_id'] and
                Path(cam['episode_id']).name == cam['episode_id'] and cam['episode_id'] not in ('.', '..'),
                label + ': episode_id must be a single directory name')


def validate_groups(rows, allow_subset):
    grouped = defaultdict(list)
    seen_trajectories, seen_episodes = set(), set()
    for row in rows:
        validate_row(row)
        tid = row['trajectory_id']
        require(tid not in seen_trajectories, 'duplicate trajectory_id: ' + tid)
        seen_trajectories.add(tid)
        for cam in row['cameras']:
            require(cam['episode_id'] not in seen_episodes, 'duplicate episode_id: ' + cam['episode_id'])
            seen_episodes.add(cam['episode_id'])
        grouped[(row['design'], row['group'])].append(row)
    for key, members in grouped.items():
        expected = {(material, shape) for material in MATERIALS for shape in
                    (('box',) if key[0] == 'A' else ('box', 'cylinder'))}
        require(len(members) == len(expected) and {(r['material'], r['shape']) for r in members} == expected,
                '%s: group must cover every material and required shape exactly once' % (key,))
        for name in ('splits', 'speed', 'direction', 'start', 'color_family'):
            require(all(r[name] == members[0][name] for r in members),
                    '%s: group differs in %s (split differences are leakage)' % (key, name))
        if key[0] == 'B':
            for material in MATERIALS:
                pair = [r for r in members if r['material'] == material]
                for name in ('density', 'mass', 'friction', 'surface', 'color_rgb'):
                    require(pair[0][name] == pair[1][name],
                            '%s %s: B shape pair differs in %s' % (key, material, name))
    if not allow_subset:
        require(len(rows) == 864 and len(seen_episodes) == 1440,
                'release requires 864 simulations / 1440 videos; use --allow-subset only for explicit trial validation')
        for design in ('A', 'B'):
            require({g for d, g in grouped if d == design} == set(range(48)),
                    design + ': release requires groups 0..47 exactly')
            families = Counter(members[0]['color_family'] for (d, _), members in grouped.items() if d == design)
            require(families == dict.fromkeys(('F0', 'F1', 'F2', 'F3'), 12),
                    design + ': expected 12 groups per color family')
            for seed in SEEDS:
                counts = Counter(members[0]['splits'][seed] for (d, _), members in grouped.items() if d == design)
                require(counts == dict(train=24, val=12, test=12),
                        '%s %s: release group split must be 24/12/12' % (design, seed))
    return grouped


def build_records(rows, data):
    records = []
    for row in rows:
        trajectory = []
        for cam in row['cameras']:
            directory = data / cam['set'] / cam['episode_id']
            require(all((directory / name).is_file() for name in FILE_NAMES),
                    'missing required episode file(s): ' + str(directory))
            record = {name: row[name] for name in FIELDS if name not in
                      ('episode_id', 'camera', 'set', 'video_sha', 'state_sha')}
            record.update({name: cam[name] for name in ('episode_id', 'camera', 'set')})
            validate_npz(directory)
            record.update(video_sha=sha256(directory / 'video.npz'),
                          state_sha=sha256(directory / 'states.npz'))
            for filename in ('physics_complete.json', 'episode_complete.json'):
                metadata = read_json(directory / filename)
                for name in FIELDS:
                    require(name in metadata and metadata[name] == record[name],
                            '%s: %s disagrees with plan/actual files in %s' % (directory, filename, name))
                if 'config' in cam:
                    require(metadata.get('camera_config') == cam['config'],
                            '%s: %s camera_config disagrees with plan' % (directory, filename))
                for name in ('candidate_id', 'candidate_index', 'texture_sha256',
                             'texture_pattern', 'visual_mesh_sha256',
                             'appearance_selection_status', 'lighting'):
                    if name in row:
                        require(metadata.get(name) == row[name],
                                '%s: %s appearance/lighting disagrees with plan in %s' % (directory, filename, name))
            for source in (row, cam):
                for name in ('video_sha', 'state_sha'):
                    require(source.get(name) in (None, record[name]), directory.as_posix() + ': plan ' + name + ' disagrees with actual file')
            records.append({name: record[name] for name in FIELDS})
            trajectory.append(record)
        if row['design'] == 'A':
            require(len({r['state_sha'] for r in trajectory}) == 1,
                    row['trajectory_id'] + ': A cameras must share identical state SHA')
    return records


def flatten(value, prefix=''):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            require('.' not in str(key), 'cannot flatten a key containing a dot: ' + str(key))
            result.update(flatten(child, prefix + '.' + str(key) if prefix else str(key)))
        return result or {prefix: '{}'}
    if isinstance(value, list):
        result = {}
        for index, child in enumerate(value):
            result.update(flatten(child, prefix + '.' + str(index)))
        return result or {prefix: '[]'}
    return {prefix: value}


def make_summary(rows, records, grouped, args, plan_sha):
    designs = {}
    for design in ('A', 'B'):
        groups = {group: members for (d, group), members in grouped.items() if d == design}
        designs[design] = dict(groups=len(groups), group_ids=sorted(groups),
                              simulations=sum(r['design'] == design for r in rows),
                              videos=sum(r['design'] == design for r in records), splits={})
        for seed in SEEDS:
            partition = {}
            for split in PARTITIONS:
                selected = sorted(g for g, members in groups.items() if members[0]['splits'][seed] == split)
                videos = [r for r in records if r['design'] == design and r['splits'][seed] == split]
                partition[split] = dict(groups=len(selected), group_ids=selected,
                                        simulations=sum(r['design'] == design and r['splits'][seed] == split for r in rows),
                                        videos=len(videos), material_video_counts=dict(Counter(r['material'] for r in videos)))
            designs[design]['splits'][seed] = partition
    full_counts = len(rows) == 864 and len(records) == 1440 and all(designs[d]['groups'] == 48 for d in designs)
    return dict(passed=True, mode='subset_validation' if args.allow_subset else 'full_release',
                release_validated=not args.allow_subset, matches_release_totals=full_counts,
                plan=str(args.plan.resolve()), plan_sha256=plan_sha, data=str(args.data.resolve()),
                simulations=len(rows), videos=len(records), videos_by_set=dict(Counter(r['set'] for r in records)),
                material_order=list(MATERIALS), frames=65, fps=32, prefix_frames=33,
                no_group_leakage=True, split_unit='(design, group); independent group IDs within each design',
                A_multiview_state_hashes_identical=True,
                actual_streaming_sha256=True, metadata_plan_and_actual_hashes_match=True,
                npz_shape_headers_validated=True,
                csv_flattening='Dotted paths for nested dictionaries and list indices; e.g. splits.91801, surface.type, start.0',
                designs=designs)


def atomic_write(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix='.' + path.name + '.', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True, type=Path, help='JSON list of all intended simulation rows')
    parser.add_argument('--data', required=True, type=Path, help='01_data directory containing the five sets')
    parser.add_argument('--out', required=True, type=Path, help='02_labels_and_splits output directory')
    parser.add_argument('--allow-subset', action='store_true', help='explicit trial mode; relax release totals, never skip missing files')
    args = parser.parse_args(argv)
    try:
        plan_bytes = args.plan.read_bytes()
        rows = read_json(args.plan)
        require(isinstance(rows, list) and bool(rows), 'plan must be a nonempty JSON list')
        grouped = validate_groups(rows, args.allow_subset)
        expected = {(cam['set'], cam['episode_id']) for row in rows for cam in row['cameras']}
        for set_name in SETS:
            directory = args.data / set_name
            if directory.is_dir():
                extras = [p.name for p in directory.iterdir() if p.is_dir() and
                          (set_name, p.name) not in expected and any((p / name).exists() for name in FILE_NAMES)]
                require(not extras, 'unplanned episode directories in %s: %s' % (set_name, extras[:10]))
        records = build_records(rows, args.data)
        if not args.allow_subset:
            require(Counter(r['set'] for r in records) == dict.fromkeys(SETS, 288),
                    'release requires exactly 288 videos in each set')
        require(args.plan.read_bytes() == plan_bytes, 'plan changed during manifest build')
        summary = make_summary(rows, records, grouped, args, hashlib.sha256(plan_bytes).hexdigest())
        flat = [flatten(record) for record in records]
        columns = list(dict.fromkeys(key for record in flat for key in record))
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)
        dump = lambda obj: (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        outputs = {'manifest_material.json': dump(records), 'labels_material.csv': buffer.getvalue().encode('utf-8'),
                   'plan_material.json': plan_bytes, 'splits_summary.json': dump(summary)}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, content in outputs.items():
            atomic_write(args.out / name, content)
        print(json.dumps({key: summary[key] for key in ('passed', 'mode', 'release_validated', 'simulations', 'videos', 'videos_by_set', 'no_group_leakage')}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, SyntaxError) as exc:
        print('manifest validation failed: %s: %s' % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
