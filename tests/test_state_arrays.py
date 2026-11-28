"""Camera views must retain the same underlying simulated states."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'code/observation_controls/project/genesis_material_pack/03_code_and_protocol/code/audit_material.py'
spec = importlib.util.spec_from_file_location('audit_material', MODULE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class StateArrays(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.paths = [Path(self.temp.name) / f'camera_{i}.npz' for i in range(3)]
        self.state = np.arange(12, dtype=np.float64).reshape(4, 3)
        for i, path in enumerate(self.paths):
            save = np.savez if i == 0 else np.savez_compressed
            save(path, position=self.state)

    def tearDown(self):
        self.temp.cleanup()

    def test_equal_arrays_with_different_compression(self):
        self.assertTrue(audit.same_states(self.paths))

    def test_changed_state_is_rejected(self):
        np.savez(self.paths[1], position=self.state + 0.1)
        self.assertFalse(audit.same_states(self.paths))

    def test_missing_view_is_rejected(self):
        self.paths[1].unlink()
        self.assertFalse(audit.same_states(self.paths))

    def test_missing_state_key_is_rejected(self):
        np.savez(self.paths[1], velocity=self.state)
        self.assertFalse(audit.same_states(self.paths))

    def test_broken_state_container_is_rejected(self):
        self.paths[1].write_bytes(b'PK\x03\x04truncated')
        self.assertFalse(audit.same_states(self.paths))


if __name__ == '__main__':
    unittest.main()
