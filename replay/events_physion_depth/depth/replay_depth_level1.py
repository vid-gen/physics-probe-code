#!/usr/bin/env python3
"""Level-1 replay for the native Video Depth Anything-B evaluation (Table 23 and the appendix text on context and
calibration).

Step 1: per sequence, recompute the frame-averaged AbsRel / delta1 of every (setting, subset, domain, coef) row from the
        released per-frame metrics (frame_metrics.csv) and compare with the released seq_summary.csv.
Step 2: recompute the dataset means with the released aggregation code (vn_aggregate_core.dmean) from the released
        per-sequence summaries and compare with every printed number.
Run from the release root:  python replay/events_physion_depth/depth/replay_depth_level1.py
"""
import csv, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]
OUT = R / 'predictions/events_physion_depth/depth/vda_native_out'
os.environ['VN_OUT'] = str(OUT)
sys.path.insert(0, str(R / 'code/events_physion_depth/depth'))
import vn_data as D
import vn_aggregate_core as A

maxerr, maxrel, maxmain, nrows = 0.0, 0.0, 0.0, 0
for v in D.VARIANTS:
    for s in D.seqs_of(v):
        fm = pd.read_csv(OUT / v / s / 'frame_metrics.csv')
        ss = pd.read_csv(OUT / v / s / 'seq_summary.csv')
        g = fm.groupby(['setting', 'subset', 'domain', 'coef'])[['abs_rel', 'delta1']].mean()
        for _, r in ss.iterrows():
            k = (r.setting, r.subset, r.domain, r.coef)
            if k not in g.index:
                continue
            for c in ('abs_rel', 'delta1'):
                e = abs(g.loc[k, c] - r[c]); maxerr = max(maxerr, e); nrows += 1
                maxrel = max(maxrel, e / max(abs(r[c]), 1e-12))
                if r.domain == 'disp' and r.coef == 'oracle_window':
                    maxmain = max(maxmain, e)
print(f'step1: {nrows} sequence-level values recomputed from per-frame metrics, max abs err {maxerr:.2e}, '
      f'max rel err {maxrel:.2e} (files store 6 significant digits), max abs err on main-protocol rows {maxmain:.2e}')

rows, cov, aud, seqs = A.load(list(D.VARIANTS))
VN = {'Bonn crop': 'bonn_lit', 'Bonn full': 'bonn_full', 'TUM full': 'tum_full'}
SET = {'Offline': ['offline'], 'Streaming': ['stream'], 'Single frame': ['current'], 'Reversed': ['reverse'],
       'Shuffled': ['shuffle_s0', 'shuffle_s1', 'shuffle_s2']}
PAPER = {
    'Offline':      [(0.0505, 0.9840, 0.0139), (0.0688, 0.9665, 0.0142), (0.1131, 0.9121, 0.0212)],
    'Streaming':    [(0.0566, 0.9836, 0.0158), (0.0986, 0.9319, 0.0171), (0.1454, 0.8581, 0.0247)],
    'Single frame': [(0.0602, 0.9835, 0.0197), (0.1026, 0.9189, 0.0220), (0.1523, 0.8341, 0.0371)],
    'Reversed':     [(0.0528, 0.9841, 0.0139), (0.0732, 0.9652, 0.0137), (0.1127, 0.9122, 0.0213)],
    'Shuffled':     [(0.0550, 0.9829, 0.0225), (0.0748, 0.9648, 0.0306), (0.1307, 0.8962, 0.0521)],
}
out = []


def rec(item, cell, paper, val):
    st = 'exact' if round(val, 4) == round(paper, 4) else 'mismatch'
    out.append(dict(item=item, cell=cell, paper=paper, replay=val, status=st))


for name, sets in SET.items():
    for ci, (col, v) in enumerate(VN.items()):
        for mi, key in enumerate(('abs_rel', 'delta1', 'tae')):
            val = float(np.mean([A.dmean(rows, v, seqs[v], key, setting=x, subset='all', domain='disp', coef='oracle_window') for x in sets]))
            rec('Table 23', f'{name} / {col} / {key}', PAPER[name][ci][mi], val)
TXT = {
    'bonn_lit': ((0.0498, 0.0503), 0.0448, (0.0553, 0.0617)),
    'bonn_full': ((0.0996, 0.1002), 0.0699, (0.0711, 0.0759)),
    'tum_full': ((0.1471, 0.1479), 0.1142, (0.1163, 0.1177)),
}
for v, (rng_s, off, rng_p) in TXT.items():
    vals = [A.dmean(rows, v, seqs[v], 'abs_rel', setting=x, subset='from32', domain='disp', coef='oracle_window')
            for x in ('stream', 'stream_from24', 'stream_from32')]
    rec('Appendix text (depth context)', f'{v} streaming 0/8/32 context min', rng_s[0], min(vals))
    rec('Appendix text (depth context)', f'{v} streaming 0/8/32 context max', rng_s[1], max(vals))
    rec('Appendix text (depth context)', f'{v} offline frames>=32', off,
        A.dmean(rows, v, seqs[v], 'abs_rel', setting='offline', subset='from32', domain='disp', coef='oracle_window'))
    vals = [A.dmean(rows, v, seqs[v], 'abs_rel', setting='offline', subset='all', domain='disp', coef=f'prefix_{n}') for n in (1, 8, 32)]
    rec('Appendix text (depth calibration)', f'{v} offline prefix-1/8/32 alignment min', rng_p[0], min(vals))
    rec('Appendix text (depth calibration)', f'{v} offline prefix-1/8/32 alignment max', rng_p[1], max(vals))
p = Path(__file__).with_name('replay_depth_level1.csv')
with p.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
bad = [o for o in out if o['status'] != 'exact']
print(f'step2: {len(out)} printed numbers checked, {len(bad)} mismatches; max |replay-paper| = '
      f'{max(abs(o["replay"] - o["paper"]) for o in out):.2e} (paper values are rounded to 4 decimals)')
for o in bad:
    print('MISMATCH', o)
