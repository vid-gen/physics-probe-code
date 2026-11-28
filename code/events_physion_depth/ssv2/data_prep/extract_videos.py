#!/usr/bin/env python3
"""Extract split videos from one gzip tar stream concatenated from 20 parts."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import tarfile
import time


DATA_ROOT = Path(os.environ.get('DATA_ROOT', '.')) / 'ssv2'
OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'data'
PART_PREFIX = '20bn-something-something-v2-'


class Parts(io.RawIOBase):
    """Read adjacent files as one forward-only byte stream."""

    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                try:
                    self.current = next(self.paths).open('rb')
                except StopIteration:
                    return 0
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        super().close()


def write_report(path, report):
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(part, path)


def extract(data_root, output_dir, splits_csv=None):
    start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / 'webm'
    destination.mkdir(exist_ok=True)
    splits_csv = splits_csv or output_dir / 'splits.csv'
    paths = [data_root / 'videos' / f'{PART_PREFIX}{index:02d}' for index in range(20)]
    wanted, found = set(), set()
    scanned = 0
    sizes = {}
    error = None
    try:
        with splits_csv.open(encoding='utf-8-sig', newline='') as handle:
            ids = [row['id'] for row in csv.DictReader(handle)]
        if len(ids) != 2320 or len(set(ids)) != 2320:
            raise ValueError(f'Expected 2320 distinct split IDs, got {len(ids)} rows/{len(set(ids))} distinct')
        if any(not vid.isdecimal() for vid in ids):
            raise ValueError('Split IDs must be numeric')
        wanted = set(ids)
        actual_parts = sorted((data_root / 'videos').glob(f'{PART_PREFIX}[0-9][0-9]'))
        if actual_parts != paths or any(not p.is_file() for p in paths):
            raise ValueError('Expected exactly archive parts 00 through 19')
        print(f'selected={len(wanted)} parts={len(paths)}', flush=True)
        with io.BufferedReader(Parts(paths), buffer_size=4 * 1024 * 1024) as stream:
            with tarfile.open(fileobj=stream, mode='r|gz', bufsize=1024 * 1024) as archive:
                for member in archive:
                    scanned += 1
                    name = Path(member.name)
                    vid = name.stem
                    if member.isfile() and name.suffix == '.webm' and vid in wanted:
                        if vid in found:
                            raise ValueError(f'Duplicate target archive member: {member.name}')
                        final = destination / f'{vid}.webm'
                        part = final.with_name(final.name + '.part')
                        count = 0
                        try:
                            source = archive.extractfile(member)
                            if source is None:
                                raise ValueError(f'No stream for archive member: {member.name}')
                            with source, part.open('wb') as target:
                                while True:
                                    chunk = source.read(1024 * 1024)
                                    if not chunk:
                                        break
                                    target.write(chunk)
                                    count += len(chunk)
                            if count != member.size or part.stat().st_size != member.size:
                                raise ValueError(f'{vid}: wrote {count}, expected {member.size}')
                            os.replace(part, final)
                        finally:
                            if part.exists():
                                part.unlink()
                        found.add(vid)
                        sizes[vid] = member.size
                    if scanned % 20000 == 0:
                        print(f'scanned={scanned} found={len(found)}/{len(wanted)} '
                              f'seconds={time.perf_counter()-start:.1f}', flush=True)
                    if found == wanted:
                        break
        if found != wanted:
            raise ValueError(f'Missing {len(wanted-found)} selected videos')
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        missing_ids = sorted(wanted - found, key=int)
        report = {'splits_csv': str(splits_csv), 'selected': len(wanted),
                  'archive_parts': [str(path) for path in paths],
                  'scanned': scanned, 'found': len(found),
                  'missing': len(missing_ids), 'missing_ids': missing_ids,
                  'bytes_extracted': sum(sizes.values()), 'member_sizes': sizes,
                  'seconds': round(time.perf_counter() - start, 6),
                  'success': error is None and len(found) == 2320,
                  'error': error}
        write_report(output_dir / 'extraction.json', report)
        print(json.dumps({key: report[key] for key in
                          ('scanned', 'found', 'missing', 'seconds', 'success', 'error')}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--splits-csv', type=Path, default=None,
                        help='Default: OUTPUT_DIR/splits.csv')
    args = parser.parse_args()
    extract(args.data_root, args.output_dir, args.splits_csv)


if __name__ == '__main__':
    main()
