#!/usr/bin/env python3
"""Create the fixed collision probe splits using only Python's standard library."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time
from collections import Counter, defaultdict


DATA_ROOT = Path(os.environ.get('DATA_ROOT', '.')) / 'ssv2'
OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'data'
SOURCE_SHA256 = '7187edd483f09bb610c3990eb2c6aaef7b291d5b9637060803d407b78ac9886e'
SEED = 20261015
RULE_VERSION = 'body-and-generic-v1'
LABELS = {'positive': 1, 'negative': 0}
CLASS_LABELS = {38: 1, 132: 1, 133: 1, 15: 1, 131: 1, 152: 1,
                36: 0, 39: 0, 40: 0, 75: 0}
QUOTAS = [
    ('test', 'validation', [(38, 41), (133, 42), (132, 50), (15, 22),
                            (131, 22), (152, 23), (39, 23), (75, 28),
                            (36, 75), (40, 74)]),
    ('train', 'train', [(38, 160), (132, 160), (133, 160), (15, 107),
                        (131, 106), (152, 107), (36, 200), (39, 200),
                        (40, 200), (75, 200)]),
    ('dev', 'train', [(38, 32), (132, 32), (133, 32), (15, 21),
                      (131, 21), (152, 22), (36, 40), (39, 40),
                      (40, 40), (75, 40)]),
]
EXCLUSION_FILES = [
    'collision_rules_review_20261013/samples.json',
    'collision_recognition_20261013/samples/visual_review.csv',
    'physics_review_20261013/review_manifest.csv',
]
FIELDS = ['id', 'set', 'orig_split', 'class_id', 'candidate_label', 'y',
          'template', 'targets', 'seed', 'rule_version', 'source_csv_sha256']


def atomic_text(path, content, encoding='utf-8'):
    part = path.with_name(path.name + '.part')
    with part.open('w', encoding=encoding, newline='') as handle:
        handle.write(content)
    os.replace(part, path)


def csv_text(fields, rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def nested_counts(counter):
    result = {}
    for (split, key), count in sorted(counter.items()):
        result.setdefault(split, {})[str(key)] = count
    return result


def load_exclusions(data_root):
    sources = defaultdict(set)
    provenance = []
    for relative in EXCLUSION_FILES:
        path = data_root / relative
        raw = path.read_bytes()
        if path.suffix == '.json':
            rows = json.loads(raw.decode('utf-8-sig'))
        else:
            rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
        ids = set()
        for row in rows:
            vid = str(row['id']).strip()
            if not vid.isdecimal():
                raise ValueError(f'Invalid exclusion ID in {relative}: {vid!r}')
            ids.add(vid)
            sources[vid].add(relative)
        provenance.append({'source': relative, 'path': str(path),
                           'sha256': hashlib.sha256(raw).hexdigest(),
                           'rows': len(rows), 'unique_ids': len(ids),
                           'ids': sorted(ids, key=int)})
    return sources, provenance


def make_splits(data_root, output_dir):
    started = time.perf_counter()
    source = data_root / 'collision_rules_review_20261013/filtered_candidates.csv'
    raw = source.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
    assert len(records) == 9047, len(records)
    assert len({r['id'] for r in records}) == len(records), 'Duplicate source IDs'
    assert {r['human_label'] for r in records} == {'unreviewed'}
    expected_counts = {('train', 1): 4499, ('train', 0): 3508,
                       ('validation', 1): 576, ('validation', 0): 464}
    source_counts = Counter((r['split'], LABELS[r['candidate_label']]) for r in records)
    assert source_counts == expected_counts, source_counts
    for row in records:
        assert row['id'].isdecimal(), row['id']
        row['class_id'] = int(row['class_id'])
        row['y'] = LABELS[row['candidate_label']]
        assert row['y'] == CLASS_LABELS[row['class_id']], row
        assert isinstance(json.loads(row['targets']), list), row['id']

    exclusions, exclusion_sources = load_exclusions(data_root)
    source_by_id = {row['id']: row for row in records}
    in_source = set(exclusions) & set(source_by_id)
    assert len(in_source) == 93, len(in_source)
    assert {source_by_id[vid]['split'] for vid in in_source} == {'validation'}
    pools = defaultdict(list)
    for row in records:
        if row['id'] not in exclusions:
            pools[(row['split'], row['class_id'])].append(row)
    for pool in pools.values():
        pool.sort(key=lambda row: int(row['id']))
    available_counts = Counter({key: len(pool) for key, pool in pools.items()})

    rng = random.Random(SEED)
    selected_ids = set()
    output_rows = []
    draw_log = []
    for target_set, original_split, class_quotas in QUOTAS:
        for class_id, count in class_quotas:
            eligible = [r for r in pools[(original_split, class_id)]
                        if r['id'] not in selected_ids]
            if len(eligible) < count:
                raise ValueError(f'{target_set} class {class_id}: '
                                 f'{len(eligible)} available, {count} required')
            picked = rng.sample(eligible, count)
            draw_log.append({'set': target_set, 'orig_split': original_split,
                             'class_id': class_id, 'quota': count,
                             'available_before_draw': len(eligible),
                             'selected_ids_in_sample_order': [r['id'] for r in picked]})
            for row in picked:
                selected_ids.add(row['id'])
                output_rows.append({'id': row['id'], 'set': target_set,
                                    'orig_split': original_split,
                                    'class_id': class_id,
                                    'candidate_label': row['candidate_label'],
                                    'y': row['y'], 'template': row['template'],
                                    'targets': row['targets'], 'seed': SEED,
                                    'rule_version': RULE_VERSION,
                                    'source_csv_sha256': source_hash})

    actual = Counter((r['set'], r['class_id']) for r in output_rows)
    expected = Counter({(name, cid): n for name, _, quotas in QUOTAS for cid, n in quotas})
    assert actual == expected, actual
    assert len(output_rows) == len(selected_ids) == 2320
    assert not selected_ids.intersection(exclusions)
    split_csv = csv_text(FIELDS, output_rows)
    excluded_rows = [{'id': vid, 'source': json.dumps(sorted(exclusions[vid]),
                                                    ensure_ascii=False)}
                     for vid in sorted(exclusions, key=int)]
    excluded_csv = csv_text(['id', 'source'], excluded_rows)
    meta = {
        'seed': SEED, 'rule_version': RULE_VERSION,
        'label_semantics': 'Rule weak labels; human_label is unreviewed for all source rows.',
        'source_csv': str(source), 'source_csv_sha256': source_hash,
        'source_rows': len(records), 'source_split_y_counts': nested_counts(source_counts),
        'source_split_class_counts': nested_counts(Counter(
            (r['split'], r['class_id']) for r in records)),
        'exclusion_sources': exclusion_sources, 'excluded_union_count': len(exclusions),
        'excluded_in_source_count': len(in_source),
        'excluded_in_source_ids': sorted(in_source, key=int),
        'excluded_outside_source_ids': sorted(set(exclusions) - set(source_by_id), key=int),
        'excluded_in_source_split_class_counts': nested_counts(Counter(
            (source_by_id[vid]['split'], source_by_id[vid]['class_id']) for vid in in_source)),
        'eligible_split_class_counts': nested_counts(available_counts),
        'sampling_protocol': {'rng': 'random.Random(seed)',
                              'pool_sort': 'numeric id ascending before every sample',
                              'set_order': [name for name, _, _ in QUOTAS],
                              'output_order': 'set order, class quota order, random.sample return order',
                              'exclude_previously_selected': True},
        'quotas_in_draw_order': draw_log, 'total_selected': len(output_rows),
        'actual_set_class_counts': nested_counts(actual),
        'actual_set_y_counts': nested_counts(Counter((r['set'], r['y']) for r in output_rows)),
        'splits_csv_sha256': hashlib.sha256(split_csv.encode('utf-8')).hexdigest(),
        'excluded_ids_csv_sha256': hashlib.sha256(excluded_csv.encode('utf-8-sig')).hexdigest(),
        'seconds': round(time.perf_counter() - started, 6),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_text(output_dir / 'splits.csv', split_csv)
    atomic_text(output_dir / 'excluded_ids.csv', excluded_csv, encoding='utf-8-sig')
    atomic_text(output_dir / 'splits_meta.json', json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'selected': len(output_rows), 'counts': nested_counts(actual),
                      'excluded_union': len(exclusions), 'excluded_in_source': len(in_source),
                      'splits_csv_sha256': meta['splits_csv_sha256'],
                      'seconds': meta['seconds']}, ensure_ascii=False), flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    make_splits(args.data_root, args.output_dir)


if __name__ == '__main__':
    main()
