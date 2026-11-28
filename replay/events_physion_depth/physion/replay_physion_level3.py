#!/usr/bin/env python3
"""Level-3 replay for Physion++ (GPU): re-extract V-JEPA 2 ViT-L features for 8 official mass test clips with the
released extractor (extract_physionpp.py, run beforehand into --feat-dir), time-pool them as in
readout_physionpp.build_cache, apply the released ridge read-out heads (heads.pt, selected pooling/layer from
readout.json) and compare with the released per-clip predictions.
Usage: python replay_physion_level3.py --feat-dir <dir written by extract_physionpp.py --uids ...> [--ckpt vjepa2_vitl_256]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

R = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument('--feat-dir', required=True)
ap.add_argument('--ckpt', default='vjepa2_vitl_256')
a = ap.parse_args()
fd = Path(a.feat_dir)
H = torch.load(R / f'readouts/events_physion_depth/physion/{a.ckpt}/heads.pt', map_location='cpu', weights_only=False)
RJ = json.loads((R / f'readouts/events_physion_depth/physion/{a.ckpt}/readout.json').read_text())
P = pd.read_parquet(R / f'predictions/events_physion_depth/physion/{a.ckpt}/preds.parquet')
uids = sorted(p.stem for p in (fd / 'test').glob('*.npz'))
rows = []
for task in ('logmass', 'speed'):
    sel = RJ[task]['ridge/best']['selection']; h = H[f'{task}/ridge/best']
    for u in uids:
        with np.load(fd / 'test' / f'{u}.npz', allow_pickle=False) as z:
            g = z['feat_global'].astype(np.float32); m = z['feat_mask'].astype(np.float32); w = z['mask_w']
        G = g.mean(1); vis = w > 0
        M = m[:, vis].mean(1) if vis.any() else G
        x = {'global': G, 'mask': M, 'concat': np.concatenate([G, M], -1)}[sel['pool']][sel['layer']].astype(np.float64)
        pred = float(((x - h['scaler_mean']) / h['scaler_scale']) @ h['coef'] + h['intercept'])
        q = P[(P['head'] == 'ridge') & (P.task == task) & (P.pool == 'best') & (P.split == 'test') & (P.uid == u)]
        if len(q) != 1:
            continue
        rows.append(dict(task=task, uid=u, pred_released=float(q.pred.iloc[0]), pred_replay=pred,
                         abs_err=abs(pred - float(q.pred.iloc[0]))))
out = Path(__file__).with_name('replay_physion_level3.csv')
with out.open('w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
for t in ('logmass', 'speed'):
    e = [r['abs_err'] for r in rows if r['task'] == t]
    print(t, 'n', len(e), 'max_abs_err', max(e) if e else None)
