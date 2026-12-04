"""Check paper-task selections against the filenames in the public release."""
import csv
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "prepare_experiment.py"
SPLITS = "manifests-001.zip"
MAIN = "raw-genesis-main-001.zip"
HEADS = "readouts-interventions-editors-001.zip"


class PrepareExperimentTests(unittest.TestCase):
    def run_selector(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)

    def archives(self, *args):
        result = self.run_selector(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {line.split()[-1] for line in result.stdout.splitlines() if line.endswith(".zip")}

    def test_future_uses_only_main_and_fitted_heads(self):
        self.assertEqual(self.archives("genesis-future", "--model", "dinov3_vitl16"), {MAIN, HEADS})

    def test_ltx_unified_mass_uses_the_second_part(self):
        self.assertEqual(self.archives("abo-mass-unified", "--model", "ltx25"),
                         {SPLITS, "readouts-full-paco-002.zip"})

    def test_abo_images_are_built_locally(self):
        help_text = self.run_selector("--help").stdout
        self.assertIn("prepare_abo.py", help_text)
        self.assertNotIn("abo-mass-data", help_text)
        self.assertNotIn("abo-material-data", help_text)
        with (ROOT / "ARCHIVES.csv").open(encoding="utf-8", newline="") as stream:
            published = {row["archive"] for row in csv.DictReader(stream)}
        self.assertFalse(any(name.startswith("raw-abo-") for name in published))
        with (ROOT / "RELEASE_MANIFEST.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                self.assertIn(row["archive"], published)
                self.assertFalse(row["path"].startswith("data/ABO_derived/"))

    def test_intphys_selects_each_part_of_the_model(self):
        for model, numbers in (("ltx25_22b", (1, 2)), ("qwen3vl_8b_vis", (2, 3))):
            with self.subTest(model=model):
                parts = {f"readouts-events-physion-depth-{number:03d}.zip" for number in numbers}
                self.assertEqual(self.archives("intphys2", "--model", model), {SPLITS} | parts)

    def test_collision_uses_row_id_of_selected_ssv2_head(self):
        self.assertEqual(self.archives("collision", "--model", "cosmos25_2b_post"),
                         {SPLITS, "readouts-events-physion-depth-003.zip"})
        wrong_task_id = self.run_selector("collision", "--model", "cosmos25_2b")
        self.assertNotEqual(wrong_task_id.returncode, 0)
        self.assertIn("cosmos25_2b_post", wrong_task_id.stderr)

    def test_full_paco_material_skips_ltx_mass_weights(self):
        for model in ("ltx25", "minimax_h3", "videomaev2_vitg", "videoprism_large"):
            with self.subTest(model=model):
                self.assertEqual(self.archives("full-paco", "--model", model),
                                 {SPLITS, "readouts-full-paco-002.zip"})

    def test_ltx_abo_layer_sweep_requires_both_parts(self):
        self.assertEqual(self.archives("abo-mass-layers", "--model", "ltx25"),
                         {SPLITS, "readouts-full-paco-001.zip", "readouts-full-paco-002.zip"})

    def test_native_scene_uses_corresponding_raw_inputs(self):
        common = {HEADS, SPLITS, "editors-native-vjepa21-001.zip"}
        self.assertEqual(self.archives("native-edits"), common | {MAIN})
        self.assertEqual(self.archives("native-edits-decorrelated"),
                         common | {"raw-genesis-decorrelated-friction-001.zip"})
