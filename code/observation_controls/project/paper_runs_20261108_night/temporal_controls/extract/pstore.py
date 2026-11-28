"""an earlier pipeline stage (paper_runs_20261108_night): route B's Genesis store (paper_runs_20261105/base_pipeline/extract_c/tstore.py, imported read-only)
to T4 and set the observation window of the Genesis main set.

  P_WIN=w32 : prefix_frames := 32 for every task except gravity (frames 0..31; 32-frame models; ordered = 0..31 exactly,
              static = frame 0 x32, terminal = frame 31 x32, shuffle = the 16 two-frame blocks (0,1)..(30,31) permuted by the
              fixed BLOCK_PERM = default_rng(92321).permutation(16) of the previous rounds, pairs kept in order)
  P_WIN=w33 : prefix_frames := 33 (frames 0..32; 33-frame models LTX-2.5 / Cosmos, native layout) = previous window
  P_WIN=old : manifest unchanged (previous rounds: prefix 33, 32-frame models used rint(linspace(0,32,32)) = 0..15,17..32)
  gravity keeps prefix 17 in every window (its videos have only 33 frames).
  P_TASKS=a,b : optional task filter for the store-based extractors (LTX / Cosmos). Do not use with the venc extractor
                (gdata asserts 1332 rows; use its --tasks option instead).
  * S.FEATURE_ROOT -> T4/features/genesis_main/<P_WIN>/store   (layout <row_model>/<group>/<episode>.npz, fp16 = tstore)
Import this BEFORE the extractor touches `store` / `data`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T = ROOT / 'paper_runs_20261105'
T4 = ROOT / 'paper_runs_20261108_night'
_BEXT = str(T / 'base_pipeline/extract_c')
if _BEXT not in sys.path:
    sys.path.append(_BEXT)
assert os.environ.get('B_GENESIS_DATASET', 'main') == 'main'
import tstore as _ts
from tstore import shard_rows
from mass_probe.genesis import data as D
from mass_probe.genesis import store as S

WIN = os.environ.get('P_WIN', '')
assert WIN in ('w32', 'w33', 'old'), 'set P_WIN=w32|w33|old'
TASKS = [t for t in os.environ.get('P_TASKS', '').split(',') if t]
S.FEATURE_ROOT = T4 / 'features/genesis_main' / WIN / 'store'
S.PID_DIR = T4 / 'temporal_controls/pids'
S.LOG_DIR = T4 / 'temporal_controls/logs_store'
S.RESULT_ROOT = T4 / 'results/_P_unused'
_orig_load_manifest = D.load_manifest


def window_prefix(row):
    if row['task'] == 'gravity' or WIN == 'old':
        return int(row['prefix_frames'])
    return 32 if WIN == 'w32' else 33


def load_manifest_P(task=None, verify_sha=True):
    rows = _orig_load_manifest(task, verify_sha)
    for r in rows:
        c = window_prefix(r)
        r['manifest_prefix_frames'] = int(r['prefix_frames'])
        r['prefix_frames'] = c
        r['observation_seconds'] = (c - 1) / 32.0
    if TASKS and task is None:
        rows = [r for r in rows if r['task'] in TASKS]
    return rows


D.load_manifest = load_manifest_P
