"""Layer-wise friction run (paper_runs_20261106_layerwise): route the Genesis rerun store (rerun_pipeline/extract_c/tstore.py, imported read-only)
to T2 and restrict the manifest to the friction batch.

  * S.FEATURE_ROOT -> T2/features/genesis_friction   (layout <row>/<group>/<episode>.npz, same as T)
  * S.PID_DIR / S.LOG_DIR -> T2/I/pids, T2/I/logs_store
  * D.load_manifest(task=None) -> only task == 'friction' rows (128, locked manifest order); task='friction' unchanged
  * fp16 storage (+fp32 fallback for |x|>=6e4) = tstore.save_episode_fp16 (unchanged)
  * SELECTED_SIGMA stays rerun_pipeline/extract_c/selected_sigma_orig.json (read only; friction -> t671 for LTX and Cosmos)
Import this as `import istore as tstore` BEFORE the extractor touches `store`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / 'paper_runs_20261105'
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / 'paper_runs_20261106_layerwise'
_BEXT = str(Path(os.environ.get("GENESIS_CODE", "")) / 'rerun_pipeline/extract_c')
if _BEXT not in sys.path:
    sys.path.append(_BEXT)
assert os.environ.get('B_GENESIS_DATASET', 'main') == 'main'
import tstore as _ts
from tstore import shard_rows
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

TASK = os.environ.get('I_GENESIS_TASK', 'friction')
S.FEATURE_ROOT = T2 / 'features/genesis_friction'
S.PID_DIR = T2 / 'I/pids'
S.LOG_DIR = T2 / 'I/logs_store'
S.RESULT_ROOT = T2 / 'results/_I_unused'
_orig_load_manifest = D.load_manifest


def load_manifest_task(task=None, verify_sha=True):
    rows = _orig_load_manifest(TASK if task is None else task, verify_sha)
    assert all(r['task'] == TASK for r in rows), 'layer-wise friction extractors only see the friction batch'
    return rows


D.load_manifest = load_manifest_task
