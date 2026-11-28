"""Native-predictor interventions (v2): PRE-REGISTERED choice of how the token-level eraser is applied (written 2026-11-05 before any candidate
result existed; criteria fixed in advance; the main future effect is never looked at).

Candidates (edit.py --apply): objonly, covw, clscenter, clsleace.  Evidence: RES/cand_<apply>/<scene>_91801/<var>/summary.json
(seed 91801 only, dose 1, 20 control iterations).  Variables judged: V = friction_mu, speed_terminal, damping_c, omega_terminal.
  C1 own readout    : context readout R2 of v after erase_1 within [-0.25, 0.25]  (near 0, not a large negative value)
  C2 non-target     : every other non-oracle scene variable u with dev within-group |r(v,u)| < 0.5:
                      |R2_u(erase_1) - R2_u(baseline)| <= 0.05
  C3 controls       : for every future head: baseline R2 - median R2 of random_full, random_pc16 and label_shuffle_global
                      erase controls <= 0.05
score = number of failed checks (lower is better); ties -> smaller mean |own R2|; then the fixed order
covw, objonly, clscenter, clsleace.  One choice for all variables and scenes.
Writes RES/apply_choice.json (+ every check) and enqueues the v2 main edit tasks (make_tasks.enqueue_main).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import core as C

CANDS = ['covw', 'objonly', 'clscenter', 'clsleace']
V = {'friction': ['friction_mu', 'speed_terminal'], 'rotation': ['damping_c', 'omega_terminal']}
SEED = 91801


def within_r(rows, a, b):
    g = np.array([r['group'] for r in rows])
    x = np.array([r[a] for r in rows], float)
    y = np.array([r[b] for r in rows], float)
    for u in np.unique(g):
        x[g == u] -= x[g == u].mean()
        y[g == u] -= y[g == u].mean()
    return float(np.corrcoef(x, y)[0, 1])


def evaluate(cand):
    checks = []
    for scene, vs in V.items():
        rows = C.label_rows(scene)
        tr, va, te = C.split_masks(rows, SEED)
        dev_rows = [r for r, m in zip(rows, tr | va) if m]
        others = [u for u, role in C.SCENES[scene]['vars'].items() if role != 'oracle']
        for v in vs:
            d = json.loads((C.RES / f'cand_{cand}' / f'{scene}_{SEED}' / v / 'summary.json').read_text())
            own = d['ctx'][v]['conditions']['erase_1']['r2']
            checks.append(dict(check='C1_own', scene=scene, var=v, value=own, ok=bool(-.25 <= own <= .25)))
            for u in others:
                if u == v:
                    continue
                r = within_r(dev_rows, v, u)
                if abs(r) >= .5:
                    checks.append(dict(check='C2_skip_collinear', scene=scene, var=v, other=u, within_r=r, ok=True))
                    continue
                dlt = d['ctx'][u]['conditions']['erase_1']['r2'] - d['ctx'][u]['baseline_r2']
                checks.append(dict(check='C2_nontarget', scene=scene, var=v, other=u, within_r=r, value=dlt,
                                   ok=bool(abs(dlt) <= .05)))
            for t, f in d['future'].items():
                for kind in ('random_full', 'random_pc16', 'label_shuffle_global'):
                    drop = f['baseline_r2'] - f['controls'][kind]['erased_r2_median']
                    checks.append(dict(check='C3_control', scene=scene, var=v, future=t, control=kind, value=drop,
                                       ok=bool(drop <= .05)))
    fails = sum(not c['ok'] for c in checks)
    own = float(np.mean([abs(c['value']) for c in checks if c['check'] == 'C1_own']))
    return dict(candidate=cand, n_failed=fails, mean_abs_own_r2=own, checks=checks)


def main():
    res = [evaluate(c) for c in CANDS]
    order = sorted(res, key=lambda r: (r['n_failed'], round(r['mean_abs_own_r2'], 6), CANDS.index(r['candidate'])))
    chosen = order[0]['candidate']
    out = dict(chosen=chosen, rule=__doc__, ranking=[(r['candidate'], r['n_failed'], r['mean_abs_own_r2']) for r in order],
               candidates=res)
    C.dump(C.RES / 'apply_choice.json', out)
    for r in order:
        print(r['candidate'], 'failed', r['n_failed'], 'mean|own|', round(r['mean_abs_own_r2'], 3),
              [(c['check'], c['var'], c.get('other', c.get('control')), round(c['value'], 3)) for c in r['checks'] if not c['ok']])
    print('CHOSEN', chosen)
    if '--no-enqueue' not in sys.argv:
        import make_tasks
        make_tasks.enqueue_main()


if __name__ == '__main__':
    main()
