#!/usr/bin/env python3
"""SSv2 collision readout for one feature row: imports readout/readout_ssv2.py (numerics unchanged) and runs
R0 -> R1 -> R3 (--run-remaining).

Arguments injected around the original readout:
  --feature-dir  OUTPUT_ROOT/features/ssv2/<row>
  --results-root OUTPUT_ROOT/results/ssv2           (R*.json = per-video dev/test probabilities,
                                                     R*_selection.pt = head weights / state_dicts)
  --splits       manifests/events_physion_depth/ssv2/splits.csv (override with SSV2_SPLITS)
  --no-summary
  slice cache    redirected to OUTPUT_ROOT/features/ssv2/_readout_cache/<row>.
Seeds, C grid, epochs, patience, bootstrap: original defaults (20261015-17, 1e-3..10, 200, 20, 1000/20261018).
Writes results/<row>/_status/readout.{DONE,FAILED}.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.environ.get('OUTPUT_ROOT', './outputs'))
READOUT_DIR = HERE / 'readout'
FEAT_ROOT = OUTPUT_ROOT / 'features/ssv2'
RESULTS = OUTPUT_ROOT / 'results/ssv2'
SPLITS = Path(os.environ.get('SSV2_SPLITS', str(HERE.parents[2] / 'manifests/events_physion_depth/ssv2/splits.csv')))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith('-'):
        sys.exit('usage: run_readout.py <ckpt_id> [extra readout_ssv2 args, e.g. --head R1 --device cuda]')
    ckpt, extra = argv[0], argv[1:]
    feat_dir = FEAT_ROOT / ckpt
    results_root = RESULTS
    cache_root = FEAT_ROOT / '_readout_cache'
    for flag, val in (('--feature-dir', None), ('--results-root', None)):
        if flag in extra:
            i = extra.index(flag); val = extra[i + 1]
            if flag == '--feature-dir': feat_dir = Path(val)
            else: results_root = Path(val)
            del extra[i:i + 2]
    if '--cache-root' in extra:
        i = extra.index('--cache-root'); cache_root = Path(extra[i + 1]); del extra[i:i + 2]
    sys.path.insert(0, str(READOUT_DIR))
    import readout_ssv2 as R
    orig_store = R.FeatureStore

    def store(feature_dir, _cache_dir, records, **kw):
        return orig_store(feature_dir, cache_root / ckpt, records, **kw)
    R.FeatureStore = store
    args = ['--row', ckpt, '--feature-dir', str(feat_dir), '--results-root', str(results_root), '--no-summary']
    if '--splits' not in extra:
        args += ['--splits', str(SPLITS)]
    if '--head' not in extra:
        args += ['--head', 'R0', '--run-remaining']
    if '--device' not in extra:
        args += ['--device', 'cuda']
    status = results_root / ckpt / '_status'
    status.mkdir(parents=True, exist_ok=True)
    (status / 'readout.FAILED').unlink(missing_ok=True)
    t0 = time.time()
    try:
        R.main(args + extra)
    except BaseException:
        (status / 'readout.FAILED').write_text(time.strftime('%F %T') + '\n')
        raise
    if all((results_root / ckpt / f'{h}.json').exists() for h in ('R0', 'R1', 'R3')):
        (status / 'readout.DONE').write_text(f'{time.strftime("%F %T")} elapsed_s={time.time() - t0:.0f}\n')
    print(f'readout finished for {ckpt} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
