#!/usr/bin/env python3
"""Install selected experiment ZIPs into the repository's artifact directories."""
import argparse
import csv
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile


def installed_name(member):
    """The published PACO ZIPs use the original top-level directory name."""
    old_prefix = 'supplement_full_paco_20261112/'
    if member.startswith(old_prefix):
        return 'paco_material_abo_mass/' + member[len(old_prefix):]
    return member


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if not name.parts or name.is_absolute() or '..' in name.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe archive path: {relative}')
    root = root.resolve()
    path = root
    for part in name.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'Symbolic-link destination: {path}')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Path escapes installation root: {relative}')
    return path


def read_catalog(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_filesystem(root, paths):
    """Keep ViT-g and ViT-G directories distinct on the target filesystem."""
    with tempfile.TemporaryDirectory(prefix='.case-check-', dir=root) as temp:
        (Path(temp) / 'ProbeCase').write_bytes(b'case test')
        if not (Path(temp) / 'probecase').exists():
            return
    seen = {}
    for name in paths:
        parts = PurePosixPath(name).parts
        for count in range(1, len(parts) + 1):
            prefix = '/'.join(parts[:count])
            previous = seen.setdefault(prefix.casefold(), prefix)
            if previous != prefix:
                raise ValueError('These artifacts require a case-sensitive Linux filesystem: '
                                 f'{previous} and {prefix} have distinct meanings.')


def same_contents(path, archive, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    with path.open('rb') as existing, archive.open(info) as source:
        while True:
            block = source.read(4 * 1024 * 1024)
            if existing.read(len(block)) != block:
                return False
            if not block:
                return True


def install(root, archive_dir, names=None, check_only=False):
    root = root.resolve()
    archive_dir = archive_dir.resolve()
    archives = read_catalog(root / 'ARCHIVES.csv')
    manifest = read_catalog(root / 'RELEASE_MANIFEST.csv')
    if len({row['path'] for row in manifest}) != len(manifest):
        raise ValueError('Duplicate paths in release manifest')
    archive_names = {row['archive'] for row in archives}
    if len(archive_names) != len(archives):
        raise ValueError('Duplicate archive names in archive catalog')
    files = {row['path']: row for row in manifest if row['scope'] == 'artifacts'}
    unknown = {row['archive'] for row in files.values()} - archive_names
    if unknown:
        raise ValueError(f'Artifact manifest references unknown archives: {sorted(unknown)}')
    if names:
        unknown = set(names) - archive_names
        if unknown:
            raise ValueError(f'Unknown archive names: {sorted(unknown)}')
        archives = [row for row in archives if row['archive'] in names]
    if not check_only:
        selected = {row['archive'] for row in archives}
        check_filesystem(root, [name for name, row in files.items() if row['archive'] in selected])

    # Inspect every selected archive before extracting any files.
    for row in archives:
        path = safe_path(archive_dir, row['archive'])
        if not path.is_file() or path.stat().st_size != int(row['bytes']):
            raise ValueError(f'Missing archive or unexpected file size: {path}')
        expected = {name for name, value in files.items() if value['archive'] == row['archive']}
        with zipfile.ZipFile(path) as archive:
            paths = [installed_name(member) for member in archive.namelist()]
            if len(paths) != len(expected) or set(paths) != expected:
                raise ValueError(f'Unexpected archive members: {path.name}')
            for info in archive.infolist():
                name = installed_name(info.filename)
                dest = safe_path(root, name)
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f'Expected a regular file: {info.filename}')
                if info.file_size != int(files[name]['bytes']):
                    raise ValueError(f'Unexpected member size: {info.filename}')
                if not check_only and dest.exists() and not same_contents(dest, archive, info):
                    raise ValueError(f'Refusing to replace a different existing file: {dest}')
        print(f'Ready: {path.name}', flush=True)
    if check_only:
        return

    for row in archives:
        with zipfile.ZipFile(safe_path(archive_dir, row['archive'])) as archive:
            for info in archive.infolist():
                dest = safe_path(root, installed_name(info.filename))
                if dest.exists():
                    if not same_contents(dest, archive, info):
                        raise ValueError(f'Refusing to replace a different existing file: {dest}')
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                descriptor, temporary = tempfile.mkstemp(prefix='.artifact-', dir=dest.parent)
                temporary = Path(temporary)
                try:
                    with os.fdopen(descriptor, 'wb') as target, archive.open(info) as source:
                        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
                    if temporary.stat().st_size != info.file_size:
                        raise ValueError(f'Incomplete extraction: {info.filename}')
                    os.chmod(temporary, (info.external_attr >> 16) & 0o777 or 0o644)
                    os.replace(temporary, dest)
                finally:
                    if temporary.exists():
                        temporary.unlink()
        print(f'Installed: {row["archive"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check archive paths, member lists, and sizes without extraction')
    parser.add_argument('--archive', action='append', help='Install named archive(s); default is all')
    args = parser.parse_args()
    try:
        install(args.root, args.archive_dir, args.archive, args.verify_only)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f'Installation error: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
