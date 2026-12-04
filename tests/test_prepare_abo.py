"""Exercise the official-image ABO reconstruction path on small generated fixtures."""
import csv
from contextlib import redirect_stdout
import io
import math
import gzip
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import prepare_abo
sys.path.insert(0, str(ROOT / "code/visual_properties_layers_scale/probe_repo/src"))
import abo_masks


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def parquet_bytes(rows):
    stream = io.BytesIO()
    pd.DataFrame(rows).to_parquet(stream, index=False)
    return stream.getvalue()


def image_bytes(mask=False, size=(12, 8)):
    stream = io.BytesIO()
    Image.new("L" if mask else "RGB", size, 255 if mask else (20, 80, 120)).save(
        stream, format="PNG" if mask else "JPEG")
    return stream.getvalue()


class PrepareAboTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="physics-probe-abo-")
        self.root = Path(self.temp.name) / "repo"
        self.archives = Path(self.temp.name) / "archives"
        self.root.mkdir()
        self.archives.mkdir()
        self.abo_root = self.root.parent / "abo"
        self.mass_root = self.root / prepare_abo.DATA_DIR / "mass136_dataset"
        self.material_root = self.root / prepare_abo.DATA_DIR / "material_pair"
        self.manifest_root = self.root / prepare_abo.MANIFEST_DIR
        mass_rows = [
            dict(sample_id="abo/CHAIR/m1", image_id="m1", product_type="CHAIR",
                 target_mass_kg=2.0, target_log2_mass=1.0, valid=True, split="train",
                 rgb_path="CHAIR/m1/orig.jpg", mask_path="CHAIR/m1/mask.png"),
            dict(sample_id="abo/CHAIR/m2", image_id="m2", product_type="CHAIR",
                 target_mass_kg=3.0, target_log2_mass=math.log2(3), valid=False, split="test",
                 rgb_path="CHAIR/m2/orig.jpg", mask_path="CHAIR/m2/mask.png"),
        ]
        material_rows = [dict(image_id="a", material="wood", product_type="TABLE", mask_source="floodfill", split_s1="train", fold_s2=0),
                         dict(image_id="b", material="metal", product_type="CHAIR", mask_source="reuse_masks_final", split_s1="test", fold_s2=1)]
        pairs = [dict(image_id_a="a", image_id_b="b", material_a="wood", material_b="metal", label=0),
                 dict(image_id_a="a", image_id_b="a", material_a="wood", material_b="wood", label=1)]
        self.mass_rows = mass_rows
        self.material_rows = material_rows
        index = []
        for iid in ("m1", "m2", "a", "b"):
            path = self.abo_root / "images/small" / f"set/{iid}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            white = Image.new("RGB", (96, 80), "white")
            white.paste((50, 65, 120), (25, 22, 70, 58))
            white.save(path)
            index.append(dict(image_id=iid, path=f"set/{iid}.jpg"))
        meta = self.abo_root / "images/metadata/images.csv.gz"
        meta.parent.mkdir(parents=True)
        meta.write_bytes(gzip.compress(csv_bytes(index)))
        relative_manifests = prepare_abo.MANIFEST_DIR.as_posix()
        bundles = {
            "manifests-001.zip": {
                f"{relative_manifests}/abo_mass136.parquet": parquet_bytes(mass_rows),
                f"{relative_manifests}/material_pair_abo.parquet": parquet_bytes(material_rows),
                f"{relative_manifests}/material_pair_abo_pairs.parquet": parquet_bytes(pairs),
            }
        }
        catalog, manifest = [], []
        for archive_name, files in bundles.items():
            archive_path = self.archives / archive_name
            with zipfile.ZipFile(archive_path, "w") as archive:
                for name, payload in files.items():
                    archive.writestr(name, payload)
                    manifest.append(dict(path=name, bytes=len(payload), scope="artifacts", archive=archive_name))
            catalog.append(dict(archive=archive_name, bytes=archive_path.stat().st_size))
        (self.root / "ARCHIVES.csv").write_bytes(csv_bytes(catalog))
        (self.root / "RELEASE_MANIFEST.csv").write_bytes(csv_bytes(manifest))

    def tearDown(self):
        self.temp.cleanup()

    def install(self):
        def segment(image, prompt, model, processor, device):
            self.assertEqual(device, "cpu")
            self.assertEqual(prompt, abo_masks.build_prompt("CHAIR"))
            return [{"mask": image[:, :, 0] < 130, "score": 1.0}]

        with redirect_stdout(io.StringIO()), mock.patch.object(abo_masks, "build_sam3", return_value=(None, None)), \
                mock.patch.object(abo_masks, "segment_by_text", side_effect=segment):
            return prepare_abo.prepare(self.root, self.archives, abo_root=self.abo_root, device="cpu")


    def test_install_and_repeat_keep_original_inputs_and_manifests(self):
        result = self.install()
        self.assertEqual(result["mass"], {"samples": 2, "valid": 1, "unique_images": 2})
        self.assertEqual(result["material"], {"samples": 2, "materials": 2, "pairs": 2})
        before = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self.install(), result)
        after = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_material_command_builds_from_official_layout(self):
        run = subprocess.run([sys.executable, str(ROOT / "tools/prepare_abo.py"),
                              "--task", "material", "--root", str(self.root),
                              "--archive-dir", str(self.archives), "--abo-root", str(self.abo_root),
                              "--device", "cpu"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("samples=2, materials=2, pairs=2", run.stdout)
        with Image.open(self.material_root / "a/mask.png") as mask:
            self.assertEqual(set(np.unique(np.asarray(mask))), {0, 255})
            self.assertEqual(mask.getpixel((0, 0)), 0)
            self.assertEqual(mask.getpixel((40, 40)), 255)

    def test_check_only_reports_missing_image_without_fetching(self):
        self.install()
        (self.mass_root / "CHAIR/m1/orig.jpg").unlink()
        with mock.patch("prepare_experiment.fetch_missing") as fetch:
            with self.assertRaisesRegex(ValueError, "Missing ABO input"):
                prepare_abo.prepare(self.root, task="mass", check_only=True)
            fetch.assert_not_called()

    def test_image_mask_size_mismatch_is_rejected(self):
        self.install()
        (self.material_root / "a/mask.png").write_bytes(image_bytes(mask=True, size=(4, 4)))
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            prepare_abo.check_inputs(self.root, "material")

    def test_sample_label_mismatch_is_rejected(self):
        self.install()
        path = self.mass_root / "samples.csv"
        samples = pd.DataFrame([dict(category=row["product_type"], image_id=row["image_id"],
                                    mass_kg=row["target_mass_kg"]) for row in self.mass_rows])
        samples.loc[0, "mass_kg"] = 7.0
        samples.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Mass label differs"):
            prepare_abo.check_inputs(self.root, "mass")

    def test_install_preserves_a_different_existing_file(self):
        self.install()
        path = self.mass_root / "CHAIR/m1/orig.jpg"
        different = b"X" * path.stat().st_size
        path.write_bytes(different)
        with self.assertRaisesRegex(ValueError, "different existing file"):
            self.install()
        self.assertEqual(path.read_bytes(), different)

    def test_pair_reference_outside_manifest_is_rejected(self):
        self.install()
        path = self.manifest_root / "material_pair_abo_pairs.parquet"
        pairs = pd.read_parquet(path)
        pairs.loc[0, "image_id_b"] = "not-in-manifest"
        pairs.to_parquet(path, index=False)
        with self.assertRaisesRegex(ValueError, "outside the material manifest"):
            prepare_abo.check_inputs(self.root, "material")

    def test_sample_split_mismatch_is_rejected(self):
        self.install()
        path = self.material_root / "samples.csv"
        samples = pd.DataFrame(self.material_rows)
        samples.loc[0, "split_s1"] = "test"
        samples.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "split_s1 differs"):
            prepare_abo.check_inputs(self.root, "material")

    def test_manifest_path_cannot_escape_data_directory(self):
        self.install()
        path = self.manifest_root / "abo_mass136.parquet"
        frame = pd.read_parquet(path)
        frame.loc[0, "rgb_path"] = "../outside.jpg"
        frame.to_parquet(path, index=False)
        with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
            prepare_abo.check_inputs(self.root, "mass")


if __name__ == "__main__":
    unittest.main()
