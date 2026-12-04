"""Artifact installation checks using small, temporary archives."""
import csv
import importlib.util
from pathlib import Path
import stat
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('installer', ROOT / 'tools/install_artifacts.py')
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class ArtifactInstaller(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='physics-probe-install-')
        self.root = Path(self.temp.name) / 'repo'
        self.downloads = Path(self.temp.name) / 'downloads'
        self.root.mkdir()
        self.downloads.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def bundle(self, name='readouts/example.txt', payload=b'test fixture', symlink=False, member=None):
        path = self.downloads / 'example.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            info = zipfile.ZipInfo(name if member is None else member)
            info.external_attr = ((stat.S_IFLNK if symlink else stat.S_IFREG) | 0o644) << 16
            archive.writestr(info, payload)
        tables = {
            'ARCHIVES.csv': [{'archive': path.name, 'bytes': path.stat().st_size}],
            'RELEASE_MANIFEST.csv': [{'path': name, 'scope': 'artifacts', 'archive': path.name, 'bytes': len(payload)}],
        }
        for filename, rows in tables.items():
            with (self.root / filename).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return name, payload

    def test_install_and_repeat_preserve_contents(self):
        name, payload = self.bundle()
        installer.install(self.root, self.downloads)
        self.assertEqual((self.root / name).read_bytes(), payload)
        installer.install(self.root, self.downloads)
        self.assertEqual((self.root / name).read_bytes(), payload)

    def test_existing_different_file_is_preserved(self):
        name, payload = self.bundle()
        dest = self.root / name
        dest.parent.mkdir()
        different = b'X' * len(payload)
        dest.write_bytes(different)
        with self.assertRaisesRegex(ValueError, 'different existing file'):
            installer.install(self.root, self.downloads)
        self.assertEqual(dest.read_bytes(), different)

    def test_published_paco_archive_uses_catalogued_path(self):
        name = 'paco_material_abo_mass/readouts/example.txt'
        _, payload = self.bundle(name)
        installer.install(self.root, self.downloads, check_only=True)
        installer.install(self.root, self.downloads)
        self.assertEqual((self.root / name).read_bytes(), payload)

    def test_unlisted_member_is_rejected(self):
        name = 'paco_material_abo_mass/readouts/example.txt'
        self.bundle(name, member='other/readouts/example.txt')
        with self.assertRaisesRegex(ValueError, 'Unexpected archive members'):
            installer.install(self.root, self.downloads)
        self.assertFalse((self.root / name).exists())

    def test_parent_path_is_rejected(self):
        self.bundle('../escaped.txt')
        with self.assertRaisesRegex(ValueError, 'Unsafe archive path'):
            installer.install(self.root, self.downloads)
        self.assertFalse((self.root.parent / 'escaped.txt').exists())

    def test_symlink_member_is_rejected(self):
        self.bundle(symlink=True)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            installer.install(self.root, self.downloads)

    def test_check_only_leaves_artifacts_uninstalled(self):
        name, _ = self.bundle()
        installer.install(self.root, self.downloads, check_only=True)
        self.assertFalse((self.root / name).exists())

    def test_unselected_case_collisions_do_not_block_installation(self):
        name, payload = self.bundle()
        with (self.root / 'ARCHIVES.csv').open('a', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow(['unselected.zip', 0])
        with (self.root / 'RELEASE_MANIFEST.csv').open('a', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['readouts/vitg/head.npz', 'artifacts', 'unselected.zip', 0])
            writer.writerow(['readouts/vitG/head.npz', 'artifacts', 'unselected.zip', 0])
        installer.install(self.root, self.downloads, names=['example.zip'])
        self.assertEqual((self.root / name).read_bytes(), payload)


if __name__ == '__main__':
    unittest.main()
