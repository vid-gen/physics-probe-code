#!/usr/bin/env python3
"""Level-1 replay for Physion++ (Tables 9 and 15): recompute the paper numbers from the released per-clip
predictions with the released evaluation code (readout_physionpp.reg_metrics, readout_lib.bootstrap_ci) and the
released label-only controls (physion_controls.py).

Run from the release root:  python replay/events_physion_depth/physion/replay_physion_level1.py
Writes replay/events_physion_depth/physion/replay_physion_level1.csv
"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R / 'code/events_physion_depth/physion'))
import readout_physionpp as rp
import physion_controls as pc

CK = {'vjepa2_vitl_256': 'V-JEPA 2 ViT-L', 'vjepa21_vitl': 'V-JEPA 2.1 ViT-L', 'videomaev2_g': 'VideoMAEv2 ViT-g',
      'videoprism_l': 'VideoPrism Large', 'qwen3vl_8b_vis': 'Qwen3-VL-8B (visual)'}
PAPER = {
    'vjepa2_vitl_256': ((0.689, 0.587, 0.762), (0.966, 0.744)),
    'vjepa21_vitl': ((0.666, 0.545, 0.744), (0.964, 0.746)),
    'videomaev2_g': ((0.681, 0.587, 0.757), (0.970, 0.778)),
    'videoprism_l': ((0.672, 0.571, 0.748), (0.958, 0.712)),
    'qwen3vl_8b_vis': ((0.652, 0.567, 0.724), (0.939, 0.614)),
}
T = pd.read_parquet(R / 'manifests/events_physion_depth/physion/trials.parquet').reset_index(drop=True)
rows = []


def add(item, model, metric, paper, replay, orig, n):
    err = abs(round(replay, 3) - paper)
    rows.append(dict(item=item, model=model, metric=metric, n_samples=n, paper=paper, replay=replay,
                     original_summary=orig, abs_err_vs_original=abs(replay - orig) if orig is not None else '',
                     status='exact' if err < 1e-9 else ('rounding' if abs(replay - paper) <= 0.0005 + 1e-12 else 'mismatch')))


for ck, name in CK.items():
    P = pd.read_parquet(R / f'predictions/events_physion_depth/physion/{ck}/preds.parquet')
    RJ = json.loads((R / f'readouts/events_physion_depth/physion/{ck}/readout.json').read_text())
    for task, item in (('logmass', 'Table 9'), ('speed', 'Table 15')):
        q = P[(P['head'] == 'ridge') & (P.task == task) & (P.pool == 'best') & (P.split == 'test')]
        t = T.set_index('uid').loc[q.uid].reset_index()
        sel = t.official.values.astype(bool)
        m = rp.reg_metrics(t, q.pred.values.astype(float), q.y.values.astype(float), sel)
        o = RJ[task]['ridge/best']['test_official']
        if task == 'logmass':
            p = PAPER[ck][0]
            add(item, name, 'R2 (official 128 test clips)', p[0], m['r2'], o['r2'], int(sel.sum()))
            add(item, name, '95% CI low', p[1], m['r2_ci'][0], o['r2_ci'][0], int(sel.sum()))
            add(item, name, '95% CI high', p[2], m['r2_ci'][1], o['r2_ci'][1], int(sel.sum()))
        else:
            p = PAPER[ck][1]
            add(item, name, 'overall R2 (official 768 test clips)', p[0], m['r2'], o['r2'], int(sel.sum()))
            add(item, name, 'scene-demeaned R2', p[1], m['r2_scenario_demeaned'], o['r2_scenario_demeaned'], int(sel.sum()))
b = pc.controls(T)
add('Table 9', 'Scene mean (control)', 'R2', 0.000, b['logmass_official'], None, 128)
add('Table 9', 'Simulator speed + scene (control)', 'R2', 0.721, b['logmass_from_speed_official'], None, 128)
add('Table 15', 'Scene mean (control)', 'overall R2', 0.865, b['speed_official'], None, 768)
add('Table 15', 'Scene mean (control)', 'scene-demeaned R2', 0.000, 0.0, None, 768)
out = Path(__file__).with_name('replay_physion_level1.csv')
with out.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['item'], r['model'], r['metric'], r['paper'], round(r['replay'], 6), r['status'], r['abs_err_vs_original'])
