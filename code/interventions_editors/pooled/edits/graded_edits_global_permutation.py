"""Add-on to graded_edits.py: GLOBAL label-permutation LEACE control (main null control), CPU only, from the saved
heads (no features).

Why: the within-stratum (within-group) label shuffle is not a null control here: most label variance is between groups,
so a within-group permutation keeps the group-mean structure and the refit LEACE direction stays close to the true
direction (|cos| in whitened space reported below; about 0.96 in the native-predictor experiment).  Global permutation
= labels permuted over ALL dev videos; 100 permutations, each applied at every alpha in {0.25, 0.5, 0.75, 1}.
Inputs  results/pooled_interventions/<ds>/heads/<model>/<run>/{leace.npz (z_pca16), future_head.npz}, labels
Output  results/pooled_interventions/<ds>/<model>/<run>/perm_global.json
usage: [GENESIS_DATASET=decorrelated] python graded_edits_global_permutation.py [--models ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'readout'))
sys.path.insert(0, str(HERE.parent / 'edits'))
sys.path.insert(0, str(HERE))
import tfeats as TF
from pkgbridge import pkg, load_npz
import fixed_readout_edits as FE
import graded_edits as GE

N_PERM = 100


def whitened_dir(basis, y):
    c = y - y.mean()
    q = basis.u.T @ c
    return q / np.linalg.norm(q)


def run(model, run_dir):
    ns = pkg()
    R, M = ns['R'], ns['M']
    E = FE._E()
    s = json.loads((run_dir / 'summary.json').read_text())
    outp = run_dir / 'perm_global.json'
    if outp.exists():
        return
    task, seed, future = s['task'], s['seed'], s['future']
    hd = GE.OUT / 'heads' / model / run_dir.name
    L = np.load(hd / 'leace.npz', allow_pickle=False)
    z = L['z_pca16']
    rows = FE.labelled_rows(task)
    assert np.array_equal(L['episode_id'], np.array([r['episode_id'] for r in rows]))
    tr, va, te = R.split_masks(rows, seed)
    dev = tr | va
    p = load_npz(hd / 'future_head.npz')
    head = (p['mean'], p['intercept'], p['weight'])
    predict = lambda q: M.regress_predict(head, q)
    yrow = lambda k: np.array([r[k] for r in rows], dtype=float)
    yt = yrow(future)[te]
    x = z[te]
    base = predict(x)
    r2b = M.r2(yt, base)
    assert abs(r2b - s['baseline_future_r2']) < 1e-9, (r2b, s['baseline_future_r2'])
    basis = E.LeaceBasis(z[dev])
    groups_dev = np.array([r['group'] for r in rows])[dev]
    edits, nontarget = s['definitions']['edits'], s['definitions']['nontarget']
    heads = {v: E.LinearHead().fit(z[dev], yrow(v)[dev], 1.) for v in set(edits.values())}
    oracle1 = s['oracle_future_r2']
    fr = lambda e: GE.FE.frac(r2b, e, oracle1) if None not in (r2b, e, oracle1) else None
    res = {}
    for tag, var in edits.items():
        yv = yrow(var)
        er = basis.fit(yv[dev])
        assert np.allclose(er.a, L[f'{tag}__a'], atol=1e-10) and np.allclose(er.b, L[f'{tag}__b'], atol=1e-10)
        q_true = whitened_dir(basis, yv[dev])
        rng = np.random.default_rng(seed + 104729 * (list(edits).index(tag) + 1))
        nulls, cos_g, cos_w = [], [], []
        for it in range(N_PERM):
            yp = rng.permutation(yv[dev])
            nl = basis.fit(yp)
            if nl.rank == 1:
                nulls.append(nl)
                cos_g.append(abs(float(whitened_dir(basis, yp) @ q_true)))
            yw = yv[dev].copy()
            for g in np.unique(groups_dev):
                ix = np.flatnonzero(groups_dev == g)
                yw[ix] = rng.permutation(yw[ix])
            if np.ptp(yw) > 0:
                cos_w.append(abs(float(whitened_dir(basis, yw) @ q_true)))
        nt = nontarget[tag]
        per_alpha = []
        for a in GE.ALPHAS:
            vals = dict(edited_r2=[], nontarget_r2=[], future_r2=[])
            for nl in nulls:
                xe = nl.erase(x, a)
                vals['edited_r2'].append(M.r2(yv[te], heads[var].predict(xe)))
                vals['nontarget_r2'].append(M.r2(yrow(nt)[te], heads[nt].predict(xe)))
                vals['future_r2'].append(M.r2(yt, predict(xe)))
            leace_r2 = next(d['future_r2'] for d in s['edits'][tag]['deletion'] if d['alpha'] == a)
            agg = dict(alpha=a, n=len(nulls))
            for k, v in vals.items():
                v = np.array([u for u in v if u is not None], float)
                if len(v):
                    agg[f'{k}_median'] = float(np.median(v))
                    agg[f'{k}_q025'], agg[f'{k}_q975'] = (float(t) for t in np.quantile(v, [.025, .975]))
            fv = np.array([u for u in vals['future_r2'] if u is not None], float)
            agg['future_frac_oracle_median'] = fr(float(np.median(fv))) if len(fv) else None
            agg['frac_q025'], agg['frac_q975'] = (fr(agg.get('future_r2_q975')), fr(agg.get('future_r2_q025'))) if len(fv) else (None, None)
            agg['leace_more_damaging_p'] = float((1 + np.sum(fv <= leace_r2)) / (len(fv) + 1)) if len(fv) and leace_r2 is not None else None
            per_alpha.append(agg)
        res[tag] = dict(variable=var, per_alpha=per_alpha,
                        abs_cos_whitened_global=dict(median=float(np.median(cos_g)), q95=float(np.quantile(cos_g, .95))) if cos_g else None,
                        abs_cos_whitened_within_group=dict(median=float(np.median(cos_w)), q05=float(np.quantile(cos_w, .05)))
                        if cos_w else None)
    pkg()['C'].dump(outp, dict(model=model, dataset=GE.DS, task=task, seed=seed, future=future, n_permutations=N_PERM,
                                kind='label_permute_global', edits=res,
                                note='labels permuted over all dev videos; LEACE refit; dose alpha applied; no norm matching'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='dinov3_vitl16,vjepa21_vitl,videomaev2_g,qwen3vl_8b_vis,vggt_1b,ltx25_22b,cosmos25_2b')
    a = ap.parse_args()
    pkg()
    for m in a.models.split(','):
        for d in sorted((GE.OUT / m).glob('*/summary.json')):
            run(m, d.parent)
        print(json.dumps(dict(ds=GE.DS, model=m, done=len(list((GE.OUT / m).glob('*/perm_global.json'))))), flush=True)


if __name__ == '__main__':
    main()
