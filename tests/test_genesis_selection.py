"""Check the published Genesis selection and the geometric overlap criterion."""

import csv
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "code/genesis_states_dynamics/selection"
sys.path.insert(0, str(SELECTION))
from select_trajectories import SPLIT_COLUMNS, Trace, find_matches, read_inputs, select


def trace(key, time, x):
    values = np.zeros((len(time), 9), dtype=np.float64)
    values[:, 0] = x
    return Trace(key, "mass", key, 0, (), np.array(time, dtype=np.float64), values)


class GenesisSelection(unittest.TestCase):
    def test_common_duration_translation_and_union_of_timestamps(self):
        candidate = trace("a", [0, 1, 2], [0, 1, 8])
        translated = trace("b", [0, 0.5, 1], [4, 4.5, 5])
        self.assertEqual(len(find_matches([candidate], [translated])), 1)
        translated.states[1, 0] += 0.25
        self.assertEqual(find_matches([candidate], [translated]), [])

    def test_threshold_is_strict_for_each_vector_quantity(self):
        a = trace("a", [0, 1], [0, 0])
        for column, threshold in ((0, 0.01), (3, 0.02), (6, 0.02)):
            with self.subTest(column=column):
                b = trace("b", [0, 1], [0, 0])
                b.states[-1, column] = threshold
                self.assertEqual(find_matches([a], [b]), [])
                b.states[-1, column] = np.nextafter(threshold, 0)
                self.assertEqual(len(find_matches([a], [b])), 1)

    def test_released_cohorts_groups_and_partitions(self):
        selected, excluded, hits = select(read_inputs(SELECTION / "selection_inputs.npz"))
        with (SELECTION / "excluded.csv").open(encoding="utf-8", newline="") as stream:
            published = list(csv.DictReader(stream))
        self.assertEqual([{**row, "branch": str(row["branch"])} for row in excluded], published)
        self.assertEqual((len(selected), len(excluded), len(hits)), (1332, 108, 36))
        self.assertEqual(len({r["group"] for r in selected}), 364)
        self.assertEqual(Counter(r["reason"] for r in excluded), {"direct_match": 36, "same_group": 72})
        self.assertEqual(len({r["trajectory_id"] for r in selected}), len(selected))
        self.assertFalse({r["group"] for r in selected} & {r["group"] for r in excluded})
        for col, sizes in zip(SPLIT_COLUMNS, [(622, 306, 404), (622, 314, 396), (606, 322, 404)]):
            self.assertEqual(Counter(r[col] for r in selected), dict(zip(("train", "val", "test"), sizes)))
            assignments = {(row["group"], row[col]) for row in selected}
            self.assertEqual(len(assignments), 364)
