"""Graded LEACE deletion vs matched random deletion, label-shuffle LEACE, and graded exchange, on the FIXED
future readout (the computation behind Table 20 and Figure 6(a)(b)).

Per model x scene x split seed x future target (same heads / PCA16 space / donors as fixed_readout_edits.py):
  edits   P = scene parameter (mass_log10 / mu / damping), S = state (terminal_speed v / omega_terminal),
          I = equal-readability irrelevant variable (end_y / end_yaw_sin), F = ORACLE (the future target itself)
  deletion   x' = x - a * P_leace (x - mu), a in {0.25, .5, .75, 1}
  random     per a: 100 random directions in the dev-feature support (LeaceBasis.v), per-sample norm matched to the
             LEACE displacement at the same a (edit_math.random_delta, reference = a * (erase(x) - x))
  shuffle    per a: 100 LEACE erasers fit on labels permuted within the pairing strata (dev), applied with dose a
  irrel.-matched  per a and P/S edit: the I-edit direction with per-sample norm matched to the P/S displacement
  exchange   doses {0, .25, .5, .75, 1}, all of P/S/I/F, donors as in fixed_readout_edits.py (fixed rank pairing inside strata)
Each edit reports 3 readouts: the edited variable (fixed ridge head on unedited dev z; + refit at each a), one
non-target variable (P/S/F edits: N = I; I edit: N = P), and the future target as a fraction of the ORACLE drop
  deletion  (R2_base - R2_edit(a)) / (R2_base - R2_oracle(a=1))     (also vs the oracle at the same a)
  exchange  (MAE_donor_base - MAE_donor_edit(d)) / (MAE_donor_base - MAE_donor_oracle(d))   (same donors)
Heads (the layer features under T/features were deleted after acceptance) ->
T/results/pooled_interventions/<ds>/heads/<model>/<task>_<seed>_<future>/:
  future_head.npz (copy of the locked future head + layer/alpha), leace.npz (basis mean/u/s/v; per edit mean/a/b;
  z_pca16 of all rows), readability_heads.npz (LinearHead mean/intercept/weight per variable), controls.npz (random
  directions per a x it, label-shuffle erasers mean/a/b per it)
Results -> T/results/pooled_interventions/<ds>/<model>/<task>_<seed>_<future>/{summary.json, dose_long.csv, predictions.npz}
ds = main (original Genesis main set) or decorrelated (GENESIS_DATASET=decorrelated; decorrelated mass/friction supplement).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'readout'))
sys.path.insert(0, str(HERE.parent / 'edits'))
import tfeats as TF
from pkgbridge import pkg, load_npz
import fixed_readout_edits as FE

DS = 'main' if TF.DATASET == 'main' else TF.DATASET
OUT = TF.T / 'results/pooled_interventions' / DS
ALPHAS = [0.25, 0.5, 0.75, 1.0]
SWAP_DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
N_RAND, N_SHUF = 100, 100


def r2_or_none(M, y, p):
    v = M.r2(y, p)
    return None if v is None else float(v)


def run_one(model, task, seed, future):
    ns = pkg()
    R, M = ns['R'], ns['M']
    E = FE._E()
    sc = FE.SCENES[task]
    tag_id = f'{task}_{seed}_{future}'
    out, hout = OUT / model / tag_id, OUT / 'heads' / model / tag_id
    if (out / 'summary.json').exists():
        return json.loads((out / 'summary.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    hout.mkdir(parents=True, exist_ok=True)
    rows = FE.labelled_rows(task)
    tr, va, te = R.split_masks(rows, seed)
    dev = tr | va
    src, info = FE.future_head(model, task, seed, future)
    layer = info['setting']['layer'] - 1
    x_all, axis = TF.load(model, task, 'ordered_target', rows)
    p = load_npz(src / 'locked_head.npz')
    z = ((x_all[:, layer] - p['pp_mean']) / p['pp_scale']) @ p['components'].T
    del x_all
    head = (p['mean'], p['intercept'], p['weight'])
    predict = lambda q: M.regress_predict(head, q)
    yrow = lambda k: np.array([r[k] for r in rows], dtype=float)
    y = yrow(future)
    with np.load(src / 'predictions.npz') as saved:
        assert np.array_equal(saved['episode_id'], np.array([r['episode_id'] for r in rows]))
        assert np.allclose(predict(z), saved['prediction'], rtol=1e-9, atol=1e-9)
    shutil.copy(src / 'locked_head.npz', hout / 'future_head.npz')
    (hout / 'future_head.json').write_text(json.dumps(dict(source=str(src), layer=info['setting']['layer'],
                                                           layer_name=axis[layer], alpha=info['setting']['alpha'])))
    groups_all = np.array([r['group'] for r in rows])
    branch_all = np.array([r['branch_label'] for r in rows])
    x, yt = z[te], y[te]
    base = predict(x)
    r2b = r2_or_none(M, yt, base)
    basis = E.LeaceBasis(z[dev])
    edits = {'P': sc['P'], 'S': sc['S'], 'I': sc['I'], 'F': future}
    nontarget = {'P': sc['I'], 'S': sc['I'], 'I': sc['P'], 'F': sc['I']}
    heads = {v: E.LinearHead().fit(z[dev], yrow(v)[dev], 1.) for v in set(edits.values())}
    hsave = {}
    for v, h in heads.items():
        hsave.update({f'{v}__mean': h.mean, f'{v}__intercept': np.asarray(h.intercept), f'{v}__weight': h.weight})
    np.savez_compressed(hout / 'readability_heads.npz', **hsave)
    erasers, donors, strata_dev_of, cross = {}, {}, {}, {}
    for tag, var in edits.items():
        yv = yrow(var)
        const_in_group = all(np.ptp(yv[te][groups_all[te] == g]) < 1e-9 for g in np.unique(groups_all[te]))
        strata_te = branch_all[te] if const_in_group else groups_all[te]
        strata_dev_of[tag] = branch_all[dev] if const_in_group else groups_all[dev]
        cross[tag] = const_in_group
        er = basis.fit(yv[dev])
        assert er.rank == 1, (tag, var, er.rank)
        erasers[tag] = er
        donors[tag] = FE.pair_donors(yv[te], strata_te)
    lsave = dict(basis_mean=basis.mean, basis_u=basis.u, basis_s=basis.s, basis_v=basis.v)
    for tag, er in erasers.items():
        lsave.update({f'{tag}__mean': er.mean, f'{tag}__a': er.a, f'{tag}__b': er.b})
    np.savez_compressed(hout / 'leace.npz', variables=np.array([f'{k}={v}' for k, v in edits.items()]),
                        z_pca16=z, episode_id=np.array([r['episode_id'] for r in rows]), **lsave)

    def three(xe, tag, refit=None):
        var, nt = edits[tag], nontarget[tag]
        pe = predict(xe)
        r2e = r2_or_none(M, yt, pe)
        d = dict(edited_r2=r2_or_none(M, yrow(var)[te], heads[var].predict(xe)),
                 nontarget_r2=r2_or_none(M, yrow(nt)[te], heads[nt].predict(xe)),
                 future_r2=r2e)
        if refit is not None:
            d['edited_refit_r2'] = r2_or_none(M, yrow(var)[te], refit.predict(xe))
        return d, pe

    oracle1 = r2_or_none(M, yt, predict(erasers['F'].erase(x, 1.0)))
    oracle_a = {a: r2_or_none(M, yt, predict(erasers['F'].erase(x, a))) for a in ALPHAS}
    fr = lambda e, o: FE.frac(r2b, e, o) if None not in (r2b, e, o) else None
    long, summ, preds = [], {}, dict(truth=yt, baseline=base, episode_id=np.array([r['episode_id'] for r in rows])[te],
                                     group=groups_all[te])
    rand_dirs, shuf_save = {}, {}
    base_three = {tag: three(x, tag)[0] for tag in edits}
    for tag, var in edits.items():
        er, nt = erasers[tag], nontarget[tag]
        yv = yrow(var)
        rng = np.random.default_rng(seed + 7919 * (list(edits).index(tag) + 1))
        nulls = []
        for it in range(N_SHUF):
            sh = yv[dev].copy()
            sd = strata_dev_of[tag]
            for s in np.unique(sd):
                ix = np.flatnonzero(sd == s)
                sh[ix] = rng.permutation(sh[ix])
            nl = basis.fit(sh)
            if nl.rank == 1:
                nulls.append(nl)
        if nulls:
            shuf_save.update({f'{tag}__mean': np.stack([n_.mean for n_ in nulls]), f'{tag}__a': np.stack([n_.a for n_ in nulls]),
                              f'{tag}__b': np.stack([n_.b for n_ in nulls])})
        erased1 = er.erase(x, 1.0)
        dI1 = erasers['I'].erase(x, 1.0) - x
        nI = np.linalg.norm(dI1, axis=1, keepdims=True)
        rows_tag = []
        for a in ALPHAS:
            xa = er.erase(x, a)
            refit = E.LinearHead().fit(er.erase(z[dev], a), yv[dev], 1.)
            t3, pe = three(xa, tag, refit)
            preds[f'{tag}_del{a:g}'] = pe
            rec = dict(kind='leace', alpha=a, **t3, future_frac_oracle=fr(t3['future_r2'], oracle1),
                       future_frac_oracle_same_alpha=fr(t3['future_r2'], oracle_a[a]))
            long.append(dict(edit=tag, variable=var, **rec))
            rows_tag.append(rec)
            ref = a * (erased1 - x)
            rr, dirs = [], []
            for it in range(N_RAND):
                dx = -E.random_delta(x - er.mean, ref, rng, basis=basis.v)
                dirs.append(dx)
                t3r, _ = three(x + dx, tag)
                rr.append(t3r)
            rand_dirs[f'{tag}__a{a:g}'] = np.stack(dirs).astype(np.float64)
            ss = [three(n_.erase(x, a), tag)[0] for n_ in nulls]
            im = None
            if tag != 'I':
                scale = np.divide(np.linalg.norm(xa - x, axis=1, keepdims=True), nI, out=np.zeros_like(nI), where=nI > 0)
                im, _ = three(x + dI1 * scale, tag)
            for kind, cc in (('random_support', rr), ('label_shuffle', ss)):
                if not cc:
                    continue
                agg = {}
                for k in ('edited_r2', 'nontarget_r2', 'future_r2'):
                    v = np.array([c[k] for c in cc if c[k] is not None], float)
                    if len(v):
                        agg[f'{k}_median'] = float(np.median(v))
                        agg[f'{k}_q025'], agg[f'{k}_q975'] = (float(q) for q in np.quantile(v, [.025, .975]))
                fv = np.array([c['future_r2'] for c in cc if c['future_r2'] is not None], float)
                agg['future_frac_oracle_median'] = fr(float(np.median(fv)), oracle1) if len(fv) else None
                agg['leace_more_damaging_p'] = float((1 + np.sum(fv <= t3['future_r2'])) / (len(fv) + 1)) \
                    if len(fv) and t3['future_r2'] is not None else None
                agg['n'] = len(cc)
                long.append(dict(edit=tag, variable=var, kind=kind, alpha=a, edited_r2=agg.get('edited_r2_median'),
                                 nontarget_r2=agg.get('nontarget_r2_median'), future_r2=agg.get('future_r2_median'),
                                 future_frac_oracle=agg['future_frac_oracle_median'], n=agg['n']))
                rec[kind] = agg
            if im is not None:
                rec['irrelevant_matched'] = dict(**im, future_frac_oracle=fr(im['future_r2'], oracle1))
                long.append(dict(edit=tag, variable=var, kind='irrelevant_matched', alpha=a, **im,
                                 future_frac_oracle=fr(im['future_r2'], oracle1)))
        donor = donors[tag]
        sw_rows = []
        for d_ in SWAP_DOSES:
            sw = er.swap(x, x[donor], d_)
            ps = predict(sw)
            orc = predict(erasers['F'].swap(x, x[donor], d_))
            om = float(np.mean(abs(orc - yt[donor])))
            m_ = FE.swap_metrics(yt, base, ps, donor)
            ed = FE.swap_metrics(yv[te], heads[var].predict(x), heads[var].predict(sw), donor)
            ntv = yrow(nt)[te]
            rec = dict(kind='exchange', dose=d_, future_r2=r2_or_none(M, yt, ps), **m_, oracle_donor_mae=om,
                       future_exchange_frac_oracle=FE.frac(m_['original_donor_mae'], m_['donor_mae'], om),
                       edited_toward_donor=ed, edited_r2_vs_donor=r2_or_none(M, yv[te][donor], heads[var].predict(sw)),
                       nontarget_r2=r2_or_none(M, ntv, heads[nt].predict(sw)),
                       nontarget_mean_abs_change=float(np.mean(abs(heads[nt].predict(sw) - heads[nt].predict(x)))),
                       nontarget_sd=float(np.std(ntv)))
            sw_rows.append(rec)
            long.append(dict(edit=tag, variable=var, kind='exchange', alpha=d_, edited_r2=rec['edited_r2_vs_donor'],
                             nontarget_r2=rec['nontarget_r2'], future_r2=rec['future_r2'],
                             future_frac_oracle=rec['future_exchange_frac_oracle']))
        preds[f'{tag}_donor'] = donor
        summ[tag] = dict(variable=var, nontarget=nt, baseline=base_three[tag], deletion=rows_tag, exchange=sw_rows,
                         n_pairs=int(np.sum(donor != np.arange(len(donor))) // 2),
                         strata='branch (cross-group)' if cross[tag] else 'group')
    np.savez_compressed(hout / 'controls.npz', **{f'random_delta__{k}': v for k, v in rand_dirs.items()},
                        **{f'shuffle__{k}': v for k, v in shuf_save.items()})
    val_r2 = 1 - info['setting']['val_loss'] / float(np.var(y[va]))
    vv, pp = yrow(sc['S']), yrow(sc['P'])
    rs = []
    for g in np.unique(groups_all):
        m = groups_all == g
        if np.ptp(vv[m]) > 1e-12 and np.ptp(pp[m]) > 1e-12:
            rs.append(abs(np.corrcoef(vv[m], pp[m])[0, 1]))
    result = dict(model=model, dataset=DS, task=task, seed=seed, future=future, layer=info['setting']['layer'],
                  layer_name=axis[layer], alpha=info['setting']['alpha'], test_videos=int(te.sum()),
                  dev_videos=int(dev.sum()), test_groups=int(len(np.unique(groups_all[te]))),
                  validation_future_r2=val_r2, future_head_qualified=bool(val_r2 > .2),
                  baseline_future_r2=r2b, oracle_future_r2=oracle1, oracle_future_r2_by_alpha=oracle_a,
                  within_group_abs_r_S_vs_P=dict(n_groups=len(rs), median=float(np.median(rs)) if rs else None,
                                                 min=float(np.min(rs)) if rs else None, max=float(np.max(rs)) if rs else None),
                  edits=summ,
                  definitions=dict(edits=edits, nontarget=nontarget, deletion_alphas=ALPHAS, exchange_doses=SWAP_DOSES,
                                   n_random=N_RAND, n_label_shuffle=N_SHUF, random_space='dev-feature support (LeaceBasis.v), '
                                   'per-sample norm matched to the LEACE displacement at the same alpha'),
                  limit='feature editing in a frozen linear readout space; not an isolated physical intervention')
    np.savez_compressed(out / 'predictions.npz', **preds)
    with (out / 'dose_long.csv').open('w', newline='') as f:
        keys = ['edit', 'variable', 'kind', 'alpha', 'edited_r2', 'nontarget_r2', 'future_r2', 'future_frac_oracle', 'n',
                'edited_refit_r2', 'future_frac_oracle_same_alpha']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(long)
    pkg()['C'].dump(out / 'summary.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(TF.MODELS))
    ap.add_argument('--tasks', default='mass,friction,rotation' if TF.DATASET == 'main' else 'mass,friction')
    ap.add_argument('--seeds', default='91801,91802,91803')
    a = ap.parse_args()
    pkg()
    seeds = [int(s) for s in a.seeds.split(',')]
    for task in a.tasks.split(','):
        FE.ensure_extra_heads(a.model, task, seeds)
        for seed in seeds:
            for fut in [FE.SCENES[task]['future']] + FE.EXTRA_FUTURE.get(task, []):
                t0 = time.time()
                r = run_one(a.model, task, seed, fut)
                e = r['edits']
                print(json.dumps(dict(model=a.model, ds=DS, task=task, seed=seed, future=fut,
                                      base=r['baseline_future_r2'], oracle=r['oracle_future_r2'],
                                      frac_del1={k: v['deletion'][-1]['future_frac_oracle'] for k, v in e.items()},
                                      s=round(time.time() - t0, 1)), default=lambda o: round(o, 3)), flush=True)


if __name__ == '__main__':
    main()
