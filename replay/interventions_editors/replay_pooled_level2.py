"""Level-2 replay of the pooled-representation interventions (Table 20, Figure 6(a)(b)) from released editors.

The original layer features were deleted, but every released editor keeps the PCA16 coordinates of all rows
(editors/pooled_leace/<model>/<cell>/leace.npz: z_pca16).  This script feeds those coordinates through the UNCHANGED
released experiment code:
  graded_edits.run_one                          LEACE deletion (alpha .25/.5/.75/1), edited / non-target / future
                                                readouts, support-restricted random directions, within-group label
                                                shuffle, graded exchange with the fixed donor pairing
  graded_edits_global_permutation.run           global label-permutation control
  random_controls.run_cell                      PCA16 full-space random directions (and support random again)
Only the feature loader is replaced: the loader returns the saved PCA16 coordinates z as a 16-dimensional "layer
feature", and the head given to the experiment code carries the identity preprocessing (pp_mean = 0, pp_scale = 1,
components = I16) with the released ridge weights, so the experiment code sees exactly the saved z (bitwise).  This
matters for the support-restricted random control: random_delta takes an SVD of the orthonormal support basis, whose
singular vectors are not unique, so round-off-level changes of z would rotate the random directions.  Labels and
splits come from manifests/interventions_editors/genesis_main_intervention_rows.csv.
Outputs: <out>/<model>/<cell>/... (recomputed summaries), replay_level2_<tag>.csv (max abs differences versus the released
per-seed results), and with --write-exchange the per-sample exchange predictions
(predictions/interventions_editors/pooled/main/<model>/<cell>/exchange_predictions_recomputed.npz).
usage: python replay_pooled_level2.py --out /tmp/replay_pooled [--models m1,m2] [--cells friction_91801_future_displacement]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RR = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/edits'))
sys.path.insert(0, str(RR / 'code/interventions_editors/pooled/readout'))
import tfeats as TF
from pkgbridge import pkg
import fixed_readout_edits as FE
import graded_edits as GE
import graded_edits_global_permutation as GP
import random_controls as RC

ED = RR / 'editors/pooled_leace'
FH = RR / 'readouts/interventions_editors/fixed_future_heads'
PRED = RR / 'predictions/interventions_editors/pooled/main'
MAN = RR / 'manifests/interventions_editors/genesis_main_intervention_rows.csv'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
NUM = ['mass_log10', 'mu', 'damping', 'terminal_speed', 'omega_terminal', 'end_y', 'end_yaw_sin', 'future_displacement',
       'future_angle', 'future_angle_abs', 'future_omega']

_ROWS = {}
for r in csv.DictReader(open(MAN)):
    d = dict(episode_id=r['episode_id'], task=r['task'], group=r['group'], trajectory_id=r['trajectory_id'],
             branch=int(r['branch']), branch_label=int(r['branch']))
    for k in NUM:
        if r[k] != '':
            d[k] = float(r[k])
    for s in ('91801', '91802', '91803'):
        d[f'split_{s}'] = r[f'split_{s}']
    _ROWS.setdefault(r['task'], []).append(d)


def rows_of(task):
    return json.loads(json.dumps(_ROWS[task]))


def diff(a, b, path=''):
    """max abs difference over all numeric leaves present in both; also counts structural mismatches."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = (0.0, 0)
        for k in set(a) & set(b):
            if k in ('source',):
                continue
            m, n = diff(a[k], b[k], path + '/' + str(k))
            out = (max(out[0], m), out[1] + n)
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = (0.0, int(len(a) != len(b)))
        for x, y in zip(a, b):
            m, n = diff(x, y, path)
            out = (max(out[0], m), out[1] + n)
        return out
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0, int(a != b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)), 0
    if a is None or b is None:
        return 0.0, int((a is None) != (b is None))
    return 0.0, int(a != b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--cells', default='')
    ap.add_argument('--write-exchange', action='store_true')
    ap.add_argument('--tag', default='all')
    a = ap.parse_args()
    ns = pkg()
    M = ns['M']
    E = FE._E()
    GE.OUT = a.out / 'main'
    FE.labelled_rows = rows_of
    recs = []
    for model in a.models.split(','):
        for cd in sorted((ED / model).iterdir()):
            cell = cd.name
            if a.cells and cell not in a.cells.split(','):
                continue
            task, seed, fut = cell.split('_', 2)
            seed = int(seed)
            t0 = time.time()
            L = np.load(cd / 'leace.npz')
            z = L['z_pca16']
            fh = FH / model / cell
            H = dict(np.load(fh / 'future_head.npz'))
            info = json.loads((fh / 'future_head_info.json').read_text())
            layer = info['layer_index_0based']
            src = a.out / '_heads_src' / model / cell
            src.mkdir(parents=True, exist_ok=True)
            for name, target in (('summary.json', fh / 'selection_summary.json'),
                                 ('predictions.npz', fh / 'future_head_predictions_all_rows.npz')):
                if not (src / name).exists():
                    os.symlink(target, src / name)
            k = z.shape[1]
            np.savez_compressed(src / 'locked_head.npz', **dict(H, pp_mean=np.zeros(k), pp_scale=np.ones(k), components=np.eye(k)))
            sel = json.loads((src / 'summary.json').read_text())
            FE.future_head = lambda model_, task_, seed_, future_, _s=src, _i=sel: (_s, _i)
            x_all = np.zeros((len(z), layer + 1, z.shape[1]))
            x_all[:, layer] = z
            axis = [f'axis{i}' for i in range(layer)] + [info['layer_name']]
            TF.load = lambda *args_, _x=x_all, _a=axis, **kw: (_x.copy(), list(_a))
            rows = rows_of(task)
            assert np.array_equal(L['episode_id'], np.array([r['episode_id'] for r in rows]))
            s_new = GE.run_one(model, task, seed, fut)
            s_old = json.loads((PRED / model / cell / 'summary.json').read_text())
            d_sum, n_sum = diff(s_new, s_old)
            GP.run(model, GE.OUT / model / cell)
            p_new = json.loads((GE.OUT / model / cell / 'perm_global.json').read_text())
            p_old = json.loads((PRED / model / cell / 'perm_global.json').read_text())
            d_perm, n_perm = diff(p_new, p_old)
            r_new = RC.run_cell(model, task, seed, fut, rows, z, (H['mean'], H['intercept'], H['weight']))
            r_old = json.loads((PRED / model / cell / 'random_controls_summary.json').read_text())
            d_rc, n_rc = diff(r_new, r_old)
            if a.write_exchange:
                rowsx = rows_of(task)
                R = ns['R']
                tr, va, te = R.split_masks(rowsx, seed)
                dev = tr | va
                basis = E.LeaceBasis(z[dev])
                x = z[te]
                head = (H['mean'], H['intercept'], H['weight'])
                predict = lambda q: M.regress_predict(head, q)
                P = np.load(PRED / model / cell / 'predictions.npz')
                out = dict(episode_id=P['episode_id'], group=P['group'], truth=P['truth'], baseline=predict(x))
                for tag, var in s_old['definitions']['edits'].items():
                    yv = np.array([r[var] for r in rowsx])
                    er = basis.fit(yv[dev])
                    donor = P[f'{tag}_donor']
                    out[f'{tag}_donor'] = donor
                    out[f'{tag}_swap1'] = predict(er.swap(x, x[donor], 1.0))
                    out[f'{tag}_oracle_swap1'] = predict(basis.fit(np.array([r[fut] for r in rowsx])[dev]).swap(x, x[donor], 1.0))
                np.savez_compressed(PRED / model / cell / 'exchange_predictions_recomputed.npz', **out)
            recs.append(dict(model=model, cell=cell, max_abs_diff_summary=d_sum, struct_mismatch_summary=n_sum,
                             max_abs_diff_global_perm=d_perm, struct_mismatch_global_perm=n_perm,
                             max_abs_diff_random_controls=d_rc, struct_mismatch_random_controls=n_rc,
                             seconds=round(time.time() - t0, 1)))
            print(json.dumps(recs[-1]), flush=True)
    with open(HERE / f'replay_level2_{a.tag}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


if __name__ == '__main__':
    main()
