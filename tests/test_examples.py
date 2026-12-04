"""Public CPU example acceptance and failure-path tests."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'examples'/'data'


class Examples(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='physics-probe-test-')
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_example(self, script, *args):
        return subprocess.run([sys.executable, '-B', str(ROOT/'examples'/script), *map(str, args)], cwd=self.work, text=True, capture_output=True, timeout=120)

    def test_released_heads_apply_to_actual_samples(self):
        sample = DATA/'native_readout/samples.npz'
        before = sample.read_bytes()
        result = self.run_example('native_readout.py', '--output-dir', self.work/'native')
        self.assertEqual(result.returncode, 0, result.stderr+result.stdout)
        report = json.loads((self.work/'native/summary.json').read_text())
        self.assertEqual(report['total_predictions'], 8)
        self.assertLess(report['maximum_absolute_error'], 1e-10)
        self.assertEqual(before, sample.read_bytes())

    def test_all_observation_table_cells_and_known_rounding(self):
        before = {p.name:p.read_bytes() for p in (DATA/'observation_controls').iterdir() if p.is_file()}
        result = self.run_example('replay_observation_controls.py', '--output-dir', self.work/'obs')
        self.assertEqual(result.returncode, 0, result.stderr+result.stdout)
        report = json.loads((self.work/'obs/summary.json').read_text())
        self.assertEqual(report['source_cells'], 966)
        self.assertLess(report['source_max_abs_error'], 1e-9)
        self.assertEqual(report['table18'], {'exact':648,'rounding':0,'mismatch':0})
        self.assertEqual(report['figure5'], {'exact':45,'rounding':3,'mismatch':0})
        after = {p.name:p.read_bytes() for p in (DATA/'observation_controls').iterdir() if p.is_file()}
        self.assertEqual(before, after)

    def test_wrong_native_predictions_fail(self):
        with np.load(DATA/'native_readout/samples.npz', allow_pickle=False) as source:
            arrays = {name:source[name].copy() for name in source.files}
        arrays['friction__reference_prediction'][0] += 0.1
        inputs = self.work/'input';inputs.mkdir()
        path = inputs/'changed.npz';np.savez_compressed(path, **arrays)
        result = self.run_example('native_readout.py', '--input-file', path, '--output-dir', self.work/'out')
        self.assertEqual(result.returncode, 1, result.stderr+result.stdout)

    def test_nonfinite_feature_fails(self):
        with np.load(DATA/'native_readout/samples.npz', allow_pickle=False) as source:
            arrays = {name:source[name].copy() for name in source.files}
        arrays['friction__features'][0, 0] = np.nan
        inputs = self.work/'input';inputs.mkdir()
        path = inputs/'invalid.npz';np.savez_compressed(path, **arrays)
        result = self.run_example('native_readout.py', '--input-file', path, '--output-dir', self.work/'out')
        self.assertEqual(result.returncode, 2, result.stderr+result.stdout)
        self.assertIn('non-finite', result.stderr)

    def test_corrupt_native_container_is_a_clear_input_error(self):
        inputs = self.work/'input'; inputs.mkdir()
        path = inputs/'broken.npz'; path.write_bytes(b'PK\x03\x04truncated')
        result = self.run_example('native_readout.py','--input-file',path,'--output-dir',self.work/'out')
        self.assertEqual(result.returncode,2,result.stderr+result.stdout)
        self.assertNotIn('Traceback',result.stderr)

    def test_missing_prediction_input_fails(self):
        inputs = self.work/'input';inputs.mkdir()
        shutil.copy2(DATA/'observation_controls/provenance.json', inputs/'provenance.json')
        result = self.run_example('replay_observation_controls.py', '--data-dir', inputs, '--output-dir', self.work/'out')
        self.assertEqual(result.returncode, 2, result.stderr+result.stdout)
        self.assertIn('Missing', result.stderr)

    def test_unexpected_table_disagreement_fails(self):
        inputs = self.work/'input';shutil.copytree(DATA/'observation_controls', inputs)
        p = inputs/'paper_values_table18.csv'
        with p.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        rows[0]['paper_value'] = str(float(rows[0]['paper_value'])+0.1)
        with p.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        result=self.run_example('replay_observation_controls.py','--data-dir',inputs,'--output-dir',self.work/'out')
        self.assertEqual(result.returncode,1,result.stderr+result.stdout)
        report=json.loads((self.work/'out/summary.json').read_text())
        self.assertEqual(report['table18']['mismatch'],1)
        self.assertFalse(report['passed'])

    def test_output_cannot_overwrite_input_directory(self):
        for script, directory in [('native_readout.py', DATA/'native_readout'), ('replay_observation_controls.py', DATA/'observation_controls')]:
            result=self.run_example(script,'--output-dir',directory)
            self.assertEqual(result.returncode,2,result.stderr+result.stdout)


if __name__ == '__main__':
    unittest.main()
