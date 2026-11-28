#!/usr/bin/env python3
"""Level-3 replay for the native depth evaluation (GPU): after re-running the released vn_infer.py + vn_eval.py for
one sequence into a scratch VN_OUT, compare the new seq_summary.csv with the released one.
Usage: python replay_depth_level3_compare.py <scratch VN_OUT> <variant> <seq>
"""
import sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[3]
new = pd.read_csv(Path(sys.argv[1]) / sys.argv[2] / sys.argv[3] / 'seq_summary.csv')
old = pd.read_csv(R / 'predictions/events_physion_depth/depth/vda_native_out' / sys.argv[2] / sys.argv[3] / 'seq_summary.csv')
k = ['setting', 'subset', 'domain', 'coef']
m = old.merge(new, on=k, suffixes=('_rel', '_new'))
for c in ('abs_rel', 'delta1', 'tae'):
    d = (m[c + '_rel'] - m[c + '_new']).abs()
    main = m[(m.domain == 'disp') & (m.coef == 'oracle_window')]
    dm = (main[c + '_rel'] - main[c + '_new']).abs()
    print(f'{c}: rows {d.notna().sum()}, max abs diff {d.max():.3e}; main protocol rows {dm.notna().sum()}, max abs diff {dm.max():.3e}')
