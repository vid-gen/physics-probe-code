"""Build the plotted values of Figure 6(a)(b) from the released per-seed results (reconstructed; the original
plotting script was not found).

Figure 6(a): one point per eligible model x scene x edited variable (48 points; rows whose three-seed mean baseline
future R^2 < 0.3 are excluded, i.e. DINOv3 and VGGT in the rotation scene): x = pre-edit fixed readout R^2 of the edited
variable, y = full-strength (alpha = 1) deletion effect / oracle.  Causal variables (m, mu, v, c, omega) vs controls
(y, sin 2psi).
Figure 6(b): per scene x edited variable, one dot per eligible model for deletion / oracle (alpha = 1) and exchange /
oracle (alpha = 1); ticks are medians over models; the gray deletion segment spans the median of the global
label-permutation control and the median of the PCA16 full-space random control; exchange values are clipped to
[-0.13, 1.13] (clipped points drawn as triangles); exchange points with a near-zero oracle (terminal-y edits in the mass
scene) are drawn gray.
All values are the same three-seed means as Table 21 (no rounding here).
usage: python make_figure6ab_data.py   -> figure6ab_data.csv, figure6ab_medians.csv (next to this script)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RR = HERE.parents[2]
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/edits'))
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/readout'))
import graded_edits_tables as GT

PRED = RR / 'predictions/interventions_editors/pooled'
GT.OUT = PRED
mr = GT.mean_rows(GT.collect('main'))
idx = {(r['model'], r['task'], r['future'], r['edit'], r['kind'], float(r['alpha'])): r for r in mr}
full = defaultdict(list)
for p in sorted((PRED / 'main').glob('*/*/random_controls_summary.json')):
    s = json.loads(p.read_text())
    for tag, e in s['edits'].items():
        for d in e['deletion']:
            if d['alpha'] == 1.0 and d.get('random_full', {}).get('future_frac_oracle_median') is not None:
                full[(s['model'], s['task'], s['future'], tag)].append(d['random_full']['future_frac_oracle_median'])
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
ROWS = [('mass', 'P', 'm', 'future_displacement', 'causal'), ('mass', 'S', 'v', 'future_displacement', 'causal'),
        ('mass', 'I', 'y', 'future_displacement', 'control'),
        ('friction', 'P', 'mu', 'future_displacement', 'causal'), ('friction', 'S', 'v', 'future_displacement', 'causal'),
        ('friction', 'I', 'y', 'future_displacement', 'control'),
        ('rotation', 'P', 'c', 'future_angle_abs', 'causal'), ('rotation', 'S', 'omega', 'future_angle', 'causal'),
        ('rotation', 'I', 'sin2psi', 'future_angle', 'control')]
CLIP = (-0.13, 1.13)
out = []
for scene, tag, sym, fut, role in ROWS:
    for m in MODELS:
        g = lambda kind, a, f: idx[(m, scene, fut, tag, kind, a)][f]
        base = idx[(m, scene, fut, 'F', 'baseline', 0.0)]['cell_baseline_future_r2']
        ex = g('exchange', 1.0, 'future_frac_oracle')
        out.append(dict(scene=scene, edit_tag=tag, variable=sym, role=role, future=fut, model=m,
                        baseline_future_r2_mean=base, eligible=int(base >= 0.3),
                        pre_edit_variable_r2=g('baseline', 0.0, 'edited_r2'),
                        deletion_over_oracle=g('leace', 1.0, 'future_frac_oracle'),
                        exchange_over_oracle=ex, exchange_plotted=float(np.clip(ex, *CLIP)),
                        exchange_clipped=int(not CLIP[0] <= ex <= CLIP[1]),
                        exchange_near_zero_oracle=int(scene == 'mass' and tag == 'I'),
                        control_global_label_permutation=g('label_permute_global', 1.0, 'future_frac_oracle'),
                        control_pca16_full_random=float(np.mean(full[(m, scene, fut, tag)])),
                        control_support_random=g('random_support', 1.0, 'future_frac_oracle')))
with open(HERE / 'figure6ab_data.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
med = []
for scene, tag, sym, fut, role in ROWS:
    rr = [r for r in out if r['scene'] == scene and r['edit_tag'] == tag and r['eligible']]
    md = lambda k: float(np.median([r[k] for r in rr]))
    med.append(dict(scene=scene, edit_tag=tag, variable=sym, role=role, n_models=len(rr),
                    median_deletion_over_oracle=md('deletion_over_oracle'), median_exchange_over_oracle=md('exchange_over_oracle'),
                    median_control_global_label_permutation=md('control_global_label_permutation'),
                    median_control_pca16_full_random=md('control_pca16_full_random')))
with open(HERE / 'figure6ab_medians.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(med[0]))
    w.writeheader()
    w.writerows(med)
print(len(out), 'rows;', sum(r['eligible'] for r in out), 'eligible points in panel (a)')
