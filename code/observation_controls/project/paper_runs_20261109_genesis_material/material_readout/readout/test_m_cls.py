"""Small deterministic CPU checks; no GPU, queue or original-source writes."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import m_cls as C

TEST_ROOT = Path(__file__).resolve().parents[1] / "mock/unit_tmp"
TEST_ROOT.mkdir(parents=True, exist_ok=True)


def sample():
    rng = np.random.default_rng(82)
    rows, features = [], []
    for group in range(8):
        for label in range(4):
            rows.append(dict(episode_id=f'{group}_{label}', trajectory_id=f'{group}_{label}', group=group,
                             material_idx=label, material=f'c{label}', splits={str(s): ('train' if (group + i) % 8 < 4 else 'val' if (group + i) % 8 < 6 else 'test') for i, s in enumerate(C.SEEDS)}))
            features.append(np.eye(4)[label] * 3 + rng.normal(0, .1, (2, 4)))
    return np.asarray(features, dtype=np.float32), rows


class ClassifierTest(unittest.TestCase):
    def test_complete_replay_cpu_anchor(self):
        x, rows = sample()
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as root:
            r = C.run(x, rows, ['L01', 'L02'], root, 'tiny', device='cpu', alphas=(.01, 1.), wds=(.01, .1), epochs=(2, 4))
            self.assertTrue(r['heads_verified'])
            self.assertEqual(r['K'], 4)
            for reader in ('ridge', 'mlp'):
                self.assertEqual(len(r['readers'][reader]['splits']), 3)
                cm = np.asarray(r['readers'][reader]['confusion_matrix'])
                self.assertEqual(cm.sum(), 24)
                for split in r['readers'][reader]['splits'].values():
                    for rec in split['layers']:
                        with np.load(rec['prediction_path']) as p:
                            np.testing.assert_array_equal(p['scores'], C.predict(rec['head_path'], x, device='cpu'))
            anchor = C.classification_anchor(x, rows, ['L01', 'L02'], Path(root) / 'anchor', device='cpu', existing_run=Path(root) / 'layerwise_tiny.json')
            self.assertTrue(anchor['ok'])
            self.assertEqual(len(anchor['checks']), 12)
            self.assertEqual(anchor['max_balanced_accuracy_difference'], 0.)

    def test_test_labels_do_not_select_or_fit(self):
        x, rows = sample()
        changed = [dict(r, splits=dict(r['splits'])) for r in rows]
        for r in changed:
            if r['splits']['91801'] == 'test':
                r['material_idx'] = (r['material_idx'] + 1) % 4
                r['material'] = f"c{r['material_idx']}"
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as root:
            opts = dict(device='cpu', seeds=(91801,), alphas=(.01, 1.), wds=(.01, .1), epochs=(2, 4))
            a = C.run(x, rows, ['L01', 'L02'], Path(root)/'original', 'tiny', **opts)
            b = C.run(x, changed, ['L01', 'L02'], Path(root)/'changed', 'tiny', **opts)
            for reader in ('ridge', 'mlp'):
                self.assertEqual(a['readers'][reader]['common_idx'], b['readers'][reader]['common_idx'])
                al = a['readers'][reader]['splits']['91801']['layers']
                bl = b['readers'][reader]['splits']['91801']['layers']
                for ar, br in zip(al, bl):
                    self.assertEqual(ar['grid'], br['grid'])
                    with np.load(ar['head_path']) as ah, np.load(br['head_path']) as bh:
                        for key in ah.files:
                            np.testing.assert_array_equal(ah[key], bh[key])

    def test_removed_class_encoding_and_leak(self):
        x, rows = sample()
        for row in rows:
            row['material_idx'] = [1, 3, 5, 8][row['material_idx']]
        y, _, actual = C.labels(rows)
        self.assertEqual(actual, [1, 3, 5, 8])
        self.assertEqual(set(y), {0, 1, 2, 3})
        rows[0]['splits']['91801'] = 'val'
        with self.assertRaises(ValueError):
            C.split_masks(rows, 91801, y)

    def test_balanced_accuracy(self):
        self.assertAlmostEqual(C.balanced_accuracy([0, 0, 0, 1], [0, 0, 1, 0], 2), 1/3)
        with self.assertRaises(ValueError):
            C.balanced_accuracy([0], [0], 2)


if __name__ == '__main__':
    unittest.main()
