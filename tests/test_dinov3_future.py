"""Exercise the Table 5 scoring step with a small fixed head and overlapping test folds."""
import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("future", ROOT / "tools/reproduce_dinov3_future.py")
future = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(future)


class FixedFutureReadout(unittest.TestCase):
    def test_selected_layer_preprocessing_and_held_out_membership(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            features = root / "features"
            features.mkdir()
            rows = []
            for i in range(4):
                episode = f"mass_{i}"
                row = dict(episode_id=episode, task="mass", future_displacement=i + 1)
                for idx, seed in enumerate(future.SEEDS):
                    row[f"split_{seed}"] = "test" if idx <= i <= idx + 1 else "train"
                rows.append(row)
                vector = np.zeros((4, 1024))
                vector[1, 0] = i + 8
                np.savez(features / f"{episode}.npz", feature_axis=future.LAYERS,
                         episode_id=episode, ordered_target=vector)

            for seed in future.SEEDS:
                head = root / "readouts/interventions_editors/fixed_future_heads/dinov3_vitl16"
                head = head / f"mass_{seed}_future_displacement"
                head.mkdir(parents=True)
                (head / "future_head_info.json").write_text(json.dumps(
                    dict(feature_mode="ordered_target", layer_index_0based=1, layer_name="L12")
                ), encoding="utf-8")
                components = np.zeros((16, 1024))
                components[0, 0] = 1
                np.savez(head / "future_head.npz", pp_mean=np.full(1024, 10.), pp_scale=np.full(1024, 2.),
                         components=components, mean=np.ones(16), weight=np.r_[2., np.zeros(15)],
                         intercept=5.)

            future.score(rows, ["displacement"], root, features, root / "output")
            with (root / "output/metrics.csv").open(newline="") as stream:
                metrics = list(csv.DictReader(stream))
            self.assertEqual([m["n_test"] for m in metrics], ["2", "2", "2", ""])
            self.assertEqual([float(m["r2"]) for m in metrics], [1.] * 4)
            with (root / "output/predictions.csv").open(newline="") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual([p["episode_id"] for p in predictions],
                             ["mass_0", "mass_1", "mass_1", "mass_2", "mass_2", "mass_3"])
