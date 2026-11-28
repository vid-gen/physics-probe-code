"""native-interventions summary: RES/edits*/<scene>_<seed>/<var>/summary.json -> csv tables + summary.txt (CPU only, small files).

  python summarize.py
Outputs (RES = OUTPUT_ROOT/results/native-interventions):
  native_dose.csv      scene, weights, seed, var, role, future target, condition (erase/swap dose), R2, drop, frac_of_oracle,
                     swap metrics (donor_mae, direction_accuracy, redirect_slope, slope_frac_of_oracle)
  native_controls.csv  dose-1 real edit vs each control kind (median erased R2, tail fractions, swap medians)
  native_ctx.csv       context-token readouts (frozen, unedited fit) of every scene variable after each dose-1 edit
  native_seedmean.csv  3-seed mean / sd of the key numbers per (scene, weights, var, future)
  summary.txt        compact text of the seed means
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import core as C


def load():
    out = {}
    roots = [('edits_main', 'main'), ('edits', 'v1'), ('edits_alltok', 'all')]
    roots += [(p.name, p.name.replace('cand_', 'cand-')) for p in sorted(C.RES.glob('cand_*'))]
    for wdir, w in roots:
        for p in sorted((C.RES / wdir).glob('*_*/*/summary.json')):
            if not (p.parent / 'DONE').exists():
                continue
            d = json.loads(p.read_text())
            out[(d['scene'], w, d['seed'], d['var'])] = d
    return out


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main():
    S = load()
    dose_rows, ctrl_rows, ctx_rows = [], [], []
    key_rows = defaultdict(list)
    for (scene, w, seed, var), d in sorted(S.items()):
        for t, f in d['future'].items():
            orc = S.get((scene, w, seed, t))
            o = orc['future'][t]['conditions'] if orc else None
            base = f['baseline_r2']
            for cname, c in f['conditions'].items():
                if cname == 'baseline':
                    continue
                op, dose = cname.split('_')
                r = dict(scene=scene, weights=w, seed=seed, var=var, role=d['role'], future=t, op=op, dose=float(dose),
                         baseline_r2=base, r2=c['r2'], drop=c['drop'], mean_abs_change=c['mean_abs_change'])
                if o and op in ('erase', 'erasenm'):
                    od = base - o[f'erase_{dose}']['r2']
                    r['oracle_drop'] = od
                    r['frac_of_oracle'] = c['drop'] / od if od > 1e-9 else None
                if op in ('swap', 'swapnm'):
                    r.update(donor_mae=c['donor_mae'], original_donor_mae=c['original_donor_mae'],
                             direction_accuracy=c['direction_accuracy'], redirect_slope=c['redirect_slope'])
                    if o:
                        osl = o[f'swap_{dose}']['redirect_slope']
                        r['oracle_redirect_slope'] = osl
                        r['slope_frac_of_oracle'] = c['redirect_slope'] / osl if abs(osl) > 1e-9 else None
                dose_rows.append(r)
                if float(dose) == 1.:
                    key_rows[(scene, w, var, d['role'], t, op)].append(r)
            for kind, c in f['controls'].items():
                ctrl_rows.append(dict(scene=scene, weights=w, seed=seed, var=var, role=d['role'], future=t, control=kind,
                                      baseline_r2=base, real_erase1_r2=f['conditions']['erase_1']['r2'],
                                      real_swap1_donor_mae=f['conditions']['swap_1']['donor_mae'],
                                      real_erase1_drop_ci95=f['erase1_drop_ci95'], **c))
                key_rows[(scene, w, var, d['role'], t, 'ctrl_' + kind)].append(dict(r2=c['erased_r2_median'],
                    tail=c['erasure_more_damaging_fraction'], swap_tail=c['swap_at_least_as_good_fraction']))
        for v, c in d['ctx'].items():
            row = dict(scene=scene, weights=w, seed=seed, edited_var=var, role=d['role'], readout_var=v,
                       baseline_r2=c['baseline_r2'])
            for cname in ('erase_0.5', 'erase_1', 'swap_1', 'random_full_erase_median', 'random_pc16_erase_median',
                          'label_shuffle_erase_median'):
                if cname in c['conditions']:
                    row[cname + '_r2'] = c['conditions'][cname]['r2']
            ctx_rows.append(row)
            if 'erase_1' in c['conditions']:
                key_rows[(scene, w, var, d['role'], 'ctx:' + v, 'erase')].append(
                    dict(baseline_r2=c['baseline_r2'], r2=c['conditions']['erase_1']['r2']))
    write(C.RES / 'native_dose.csv', dose_rows)
    write(C.RES / 'native_controls.csv', ctrl_rows)
    write(C.RES / 'native_ctx.csv', ctx_rows)
    mean_rows, lines = [], []
    for k, rs in sorted(key_rows.items()):
        scene, w, var, role, t, op = k
        r = dict(scene=scene, weights=w, var=var, role=role, target=t, op=op, n_seeds=len(rs))
        for m in ('baseline_r2', 'r2', 'drop', 'frac_of_oracle', 'direction_accuracy', 'redirect_slope',
                  'slope_frac_of_oracle', 'tail', 'swap_tail'):
            vals = [x[m] for x in rs if x.get(m) is not None]
            if vals:
                r[m + '_mean'] = float(np.mean(vals))
                r[m + '_sd'] = float(np.std(vals))
        mean_rows.append(r)
        txt = ' '.join(f"{m[:-5]}={r[m]:.3f}" for m in r if m.endswith('_mean'))
        lines.append(f'{scene:8s} w={w:3s} {var:20s} {role:10s} {t:26s} {op:22s} seeds={len(rs)} {txt}')
    write(C.RES / 'native_seedmean.csv', mean_rows)
    notes = HERE / 'acceptance_notes.txt'
    head = notes.read_text() + '\n' if notes.exists() else ''
    (C.RES / 'summary.txt').write_text(head +
        'native-interventions paper intervention section native-predictor interventions: token-level LEACE on V-JEPA 2.1-L native predictor (Genesis friction / rotation).\n'
        'Rows: dose-1 erase / swap on the frozen future readout of predicted tokens; ctrl_* = control medians; '
        'ctx:* = frozen context-token readouts after dose-1 erasure. Seed means over 91801-3 (sd in csv).\n'
        'frac_of_oracle = drop / drop of erasing the future target itself; slope = (pred change . desired change)/|desired|^2.\n'
        'Schemes: w=main = v2 main table (object-weighted statistics, apply rule chosen by the pre-registered select_apply.py, '
        'see apply_choice.json); w=v1 = first version (object-weighted statistics, same map on every token; pushes background '
        'tokens off-distribution, appendix); w=all = unweighted statistics (appendix); w=cand-* = candidate runs (seed 91801).\n'
        'erasenm/swapnm = irrelevant-variable edit norm-matched token by token to the scene parameter edit.\n'
        'LIMITATION friction: mu, speed_terminal and end_x are nearly collinear in this dataset (within-group |r| 0.98-1.0), '
        'so parameter and state are NOT separable here; to be re-run on the decorrelated friction scene with independently sampled '
        'mu and initial speed (see run notes).\n'
        'rotation: primary readout for damping_c = future_angle_abs (c is linearly unrelated to the signed angle, r~0); '
        'signed future_angle is reported as secondary (and is the primary readout for the signed omega_terminal).\n\n'
        + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
