#!/usr/bin/env python3
"""Physion++ readout for one checkpoint (GPU fp64; see readout_lib.py and README.md).

Features : time-mean of feat_global / feat_mask (mask: mean over slices with target visible; no visible slice ->
           global, counted) and their concatenation ('concat'), every layer.
Selection: 5-fold CV on the 800 readout trials (folds stratified by scenario x label, trials.parquet:cv5);
           (pooling, layer, hparam) chosen on CV only, then refit on all readout rows and evaluated once on test.
Tasks    : ocp  (official object-contact prediction, binary)  heads: LR-unified, LR-separate (per property), MLP 256-64
           logmass (log10 target mass; mass_collision + mass_waterpush), speed (mean target speed in [0,sfp), m/s),
           secondary: logspeed (log10(speed+1e-3)), logstarmass (log10 star-object mass, all 3 mass scenarios)  head: ridge
Outputs  : $OUTPUT_ROOT/physionpp_results/<ckpt>/{readout.json, preds.parquet, cv_curves.parquet, heads.pt, READOUT_DONE.json}

Usage: python readout_physionpp.py --ckpt vjepa21_vitG [--device cuda] [--synthetic] [--feat-dir DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readout_lib as rl

DATA = Path(os.environ.get('DATA_ROOT', '.')) / 'physionpp'
FEAT = Path(os.environ.get('OUTPUT_ROOT', '.')) / 'features_venc' / 'physionpp'
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
ALPHAS = [10.0 ** e for e in np.arange(-1, 6.01, 0.5)]
POOLS = ['global', 'mask', 'concat']
REG_TASKS = {'logmass': ('mass_task', 'y_logmass'), 'speed': (None, 'y_speed'),
             'logspeed': (None, 'y_logspeed'), 'logstarmass': ('starmass_task', 'y_logstarmass')}
MLP_SEEDS = [20261024, 20261025, 20261026]
MLP_EPOCHS = 200


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def build_cache(trials, feat_dir: Path, cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z['uids']) == list(trials.uid):
            return z['G'], z['M'], z['mask_valid']
        log('cache uid mismatch -> rebuild')
    G = M = None
    valid = np.zeros(len(trials), bool)
    for i, (s, u) in enumerate(zip(trials.split, trials.uid)):
        with np.load(feat_dir / s / f'{u}.npz', allow_pickle=False) as z:
            g = z['feat_global'].astype(np.float32)
            m = z['feat_mask'].astype(np.float32)
            w = z['mask_w']
        if G is None:
            L, T, D = g.shape
            G = np.empty((L, len(trials), D), np.float32)
            M = np.empty_like(G)
        G[:, i] = g.mean(1)
        vis = w > 0
        if vis.any():
            M[:, i] = m[:, vis].mean(1)
            valid[i] = True
        else:
            M[:, i] = G[:, i]
        if i % 400 == 0:
            log('cache', i, '/', len(trials))
    tmp = cache.with_name(cache.name + '.tmp.npz')
    np.savez(tmp, G=G, M=M, mask_valid=valid, uids=np.array(trials.uid.tolist()))
    os.replace(tmp, cache)
    return G, M, valid


def synthetic(trials, L=4, D=64, seed=0):
    """Pipeline test: features carry label/targets on a few layers + noise."""
    rng = np.random.default_rng(seed)
    n = len(trials)
    G = rng.normal(size=(L, n, D)).astype(np.float32)
    M = rng.normal(size=(L, n, D)).astype(np.float32)
    sig = np.stack([trials.y_ocp.values * 2 - 1, np.nan_to_num(trials.y_logmass.values), trials.y_speed.values,
                    np.nan_to_num(trials.y_logstarmass.values)], 1)
    for l in range(L):
        G[l, :, :4] += (l / L) * sig
        M[l, :, :4] += (1 - l / L) * sig
    return G, M, np.ones(n, bool)


def layer_X(G, M, pool, l, dev):
    if pool == 'global':
        x = G[l]
    elif pool == 'mask':
        x = M[l]
    else:
        x = np.concatenate([G[l], M[l]], 1)
    return torch.as_tensor(x, device=dev).to(torch.float64)


def lr_cv(X, y, folds, rows, Cs):
    """X (N,d) on device; rows: index array of readout rows used; returns (n_C,) mean fold AUROC, OOF probs (n_C, len(rows))."""
    yr = y[rows]
    oof = np.zeros((len(Cs), len(rows)))
    aucs = np.zeros((len(Cs), 5))
    for k in range(5):
        tr = folds[rows] != k
        va = ~tr
        Xtr = X[rows[tr]]
        m = rl.RowSpaceLogistic(Xtr, torch.as_tensor(yr[tr], device=X.device))
        beta = None
        for j, C in enumerate(Cs):
            w, b, beta, _ = m.fit(C, beta)
            p = torch.sigmoid(m.decision(X[rows[va]], w, b)).cpu().numpy()
            oof[j, va] = p
            aucs[j, k] = rl.auroc(yr[va], p)
    return np.nanmean(aucs, 1), oof


def lr_refit(X, y, rows, C):
    m = rl.RowSpaceLogistic(X[rows], torch.as_tensor(y[rows], device=X.device))
    w, b, _, info = m.fit(C)
    prob = torch.sigmoid(m.decision(X, w, b)).cpu().numpy()
    return prob, rl.logistic_state(m.mean, m.scale, w, b, C, info)


def ridge_cv(X, y, folds, rows, alphas):
    yr = y[rows]
    oof = np.zeros((len(alphas), len(rows)))
    for k in range(5):
        tr = folds[rows] != k
        va = ~tr
        r = rl.Ridge(X[rows[tr]], torch.as_tensor(yr[tr], device=X.device))
        W = r.coefs(alphas)
        oof[:, va] = r.predict(X[rows[va]], W).T.cpu().numpy()
    return np.array([rl.r2(yr, oof[j]) for j in range(len(alphas))]), oof


def ridge_refit(X, y, rows, alpha):
    r = rl.Ridge(X[rows], torch.as_tensor(y[rows], device=X.device))
    W = r.coefs([alpha])
    pred = r.predict(X, W)[:, 0].cpu().numpy()
    return pred, rl.ridge_state(r, W[:, 0], alpha)


def pick(scores, larger_tie_last=False):
    """argmax over a flat list of (score, key); first maximum wins unless larger_tie_last (ridge: larger alpha)."""
    best = None
    for sc, key in scores:
        if not np.isfinite(sc):
            continue
        if best is None or sc > best[0] + 1e-12 or (larger_tie_last and abs(sc - best[0]) <= 1e-12):
            best = (sc, key)
    return best


def clf_metrics(t, prob, sel):
    y = t.y_ocp.values[sel]
    p = prob[sel]
    out = dict(n=int(sel.sum()), acc=float(((p >= 0.5) == y).mean()), auroc=rl.auroc(y, p),
               acc_ci=rl.bootstrap_ci(lambda a, b: float(((b >= .5) == a).mean()), [y, p]),
               auroc_ci=rl.bootstrap_ci(rl.auroc, [y, p]))
    out['by_property'] = {pr: dict(n=int(m.sum()), acc=float(((p[m] >= .5) == y[m]).mean()), auroc=rl.auroc(y[m], p[m]))
                          for pr in sorted(t.property.unique()) for m in [t.property.values[sel] == pr] if m.any()}
    return out


def human_metrics(t, prob):
    o = t.official.values
    h = t.human_pyes.values
    out = dict(pearson_all=rl.pearson(prob[o], h[o]),
               pearson_all_ci=rl.bootstrap_ci(rl.pearson, [prob[o], h[o]]))
    out['pearson_by_property'] = {pr: rl.pearson(prob[o & (t.property.values == pr)], h[o & (t.property.values == pr)])
                                  for pr in sorted(t.property.unique())}
    out['pearson_by_property_mean'] = float(np.nanmean(list(out['pearson_by_property'].values())))
    for sub in ['pair_easy', 'pair_hard']:
        m = t[sub].values.astype(bool)
        y = t.y_ocp.values[m]
        out[sub] = dict(n=int(m.sum()), acc=float(((prob[m] >= .5) == y).mean()), pearson=rl.pearson(prob[m], h[m]),
                        human_acc=float(np.mean(t.human_acc.values[m])))
    out['human_acc_official'] = float(np.mean(t.human_acc.values[o]))
    return out


def reg_metrics(t, pred, y, sel):
    yy, pp = y[sel], pred[sel]
    out = dict(n=int(sel.sum()), r2=rl.r2(yy, pp), pearson=rl.pearson(yy, pp), r2_ci=rl.bootstrap_ci(rl.r2, [yy, pp]))
    sc = t.scenario.values[sel]
    per = {s: rl.r2(yy[sc == s], pp[sc == s]) for s in sorted(set(sc)) if (sc == s).sum() >= 5}
    out['r2_by_scenario'] = per
    out['r2_within_scenario_mean'] = float(np.nanmean(list(per.values()))) if per else float('nan')
    yd, pd_ = yy.copy(), pp.copy()
    for s_ in set(sc):
        m = sc == s_
        yd[m] -= yy[m].mean(); pd_[m] -= pp[m].mean()
    out['r2_scenario_demeaned'] = rl.r2(yd, pd_)
    pr = {s_: rl.pearson(yy[sc == s_], pp[sc == s_]) for s_ in sorted(set(sc)) if (sc == s_).sum() >= 5}
    out['pearson_by_scenario'] = pr
    out['pearson_within_scenario_mean'] = float(np.nanmean(list(pr.values()))) if pr else float('nan')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--feat-dir', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--mlp-epochs', type=int, default=MLP_EPOCHS)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    dev = torch.device(a.device)
    out = Path(a.out) if a.out else Path(os.environ.get('OUTPUT_ROOT', '.')) / 'physionpp_results' / (a.ckpt + ('_synthetic' if a.synthetic else ''))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'READOUT_DONE.json').exists() and not a.force:
        log('already done', out)
        return 0
    t0 = time.time()
    trials = pd.read_parquet(Path(a.data) / 'meta' / 'trials.parquet').reset_index(drop=True)
    if a.synthetic:
        G, M, mvalid = synthetic(trials)
        feat_info = dict(synthetic=True)
    else:
        fd = Path(a.feat_dir) if a.feat_dir else FEAT / a.ckpt
        if not (fd / 'EXTRACT_DONE.json').exists():
            raise SystemExit(f'features incomplete: {fd}/EXTRACT_DONE.json missing')
        G, M, mvalid = build_cache(trials, fd, fd / 'timemean_cache.npz')
        feat_info = dict(feat_dir=str(fd), protocol=json.loads((fd / 'protocol.json').read_text())['protocol_hash'])
    L = G.shape[0]
    log('features', G.shape, 'mask-valid', int(mvalid.sum()), '/', len(mvalid))
    ro = trials.split.values == 'readout'
    te = ~ro
    folds = trials.cv5.values
    y_ocp = trials.y_ocp.values.astype(np.float64)
    rows_all = np.flatnonzero(ro)
    props = sorted(trials.property.unique())
    curves, preds, heads = [], [], {}
    res = dict(ckpt=a.ckpt, n_layers=L, feat=feat_info, mask_valid=int(mvalid.sum()), n_trials=len(trials),
               protocol=dict(selection='5-fold CV on readout (cv5), refit on all 800 readout rows', Cs=CS, alphas=ALPHAS,
                             pools=POOLS, threshold=0.5, mlp=dict(arch='D-256-64-1 ReLU', opt='AdamW lr1e-3 wd1e-2 batch64',
                                                                  seeds=MLP_SEEDS, max_epochs=a.mlp_epochs)))
    sep_scores = {p: [] for p in props}
    uni_scores = []
    reg_scores = {k: [] for k in REG_TASKS}
    prop_groups = [np.flatnonzero(ro & (trials.property.values == pr)) for pr in props]
    reg_rows = {task: np.flatnonzero(ro if mc is None else ro & trials[mc].values) for task, (mc, _) in REG_TASKS.items()}
    for pool in POOLS:
        for l in range(L):
            X = layer_X(G, M, pool, l, dev)
            fd_all = rl.FoldDesigns(X, [rows_all], folds)
            auc = np.nanmean(rl.cv_logistic(fd_all, y_ocp, CS)[0], 1)
            for j, C in enumerate(CS):
                curves.append(dict(task='ocp', head='lr_unified', pool=pool, layer=l, hparam=C, cv=auc[j]))
                uni_scores.append((auc[j], (pool, l, C)))
            fd_p = rl.FoldDesigns(X, prop_groups, folds)
            auc_p = np.nanmean(rl.cv_logistic(fd_p, y_ocp, CS), 2)
            del fd_p
            for gi, pr in enumerate(props):
                for j, C in enumerate(CS):
                    curves.append(dict(task='ocp', head=f'lr_separate_{pr}', pool=pool, layer=l, hparam=C, cv=auc_p[gi, j]))
                    sep_scores[pr].append((auc_p[gi, j], (pool, l, C)))
            for task, (mask_col, ycol) in REG_TASKS.items():
                y = np.nan_to_num(trials[ycol].values.astype(np.float64))
                fd = fd_all if mask_col is None else rl.FoldDesigns(X, [reg_rows[task]], folds)
                r2s = rl.cv_ridge(fd, y, ALPHAS)[0]
                for j, al in enumerate(ALPHAS):
                    curves.append(dict(task=task, head='ridge', pool=pool, layer=l, hparam=al, cv=r2s[j]))
                    reg_scores[task].append((r2s[j], (pool, l, al)))
            del X, fd_all
            if l % 8 == 0:
                log('pool', pool, 'layer', l, round(time.time() - t0, 1), 's')
        log('pool', pool, 'done', round(time.time() - t0, 1), 's')
    cv_df = pd.DataFrame(curves)
    cv_df.to_parquet(out / 'cv_curves.parquet')

    def best_per_pool(scores, ridge=False):
        d = {}
        for pool in POOLS + ['best']:
            sc = scores if pool == 'best' else [s for s in scores if s[1][0] == pool]
            b = pick(sc, larger_tie_last=ridge)
            d[pool] = dict(cv=float(b[0]), pool=b[1][0], layer=int(b[1][1]), hparam=float(b[1][2]))
        return d

    res['ocp'] = {}
    sel_u = best_per_pool(uni_scores)
    for pool, s in sel_u.items():
        X = layer_X(G, M, s['pool'], s['layer'], dev)
        prob, st = lr_refit(X, y_ocp, rows_all, s['hparam'])
        key = f'lr_unified/{pool}'
        heads[key] = st
        res['ocp'][key] = dict(selection=s, test_official=clf_metrics(trials, prob, te & trials.official.values),
                               test_all=clf_metrics(trials, prob, te), human=human_metrics(trials, prob))
        preds.append(pd.DataFrame(dict(uid=trials.uid, task='ocp', head='lr_unified', pool=pool, layer=s['layer'], hparam=s['hparam'],
                                       y=y_ocp, pred=prob)))
    for pool in POOLS + ['best']:
        prob = np.full(len(trials), np.nan)
        sels = {}
        for pr in props:
            s = best_per_pool(sep_scores[pr])[pool]
            rows = np.flatnonzero(ro & (trials.property.values == pr))
            X = layer_X(G, M, s['pool'], s['layer'], dev)
            p_all, st = lr_refit(X, y_ocp, rows, s['hparam'])
            m = trials.property.values == pr
            prob[m] = p_all[m]
            heads[f'lr_separate/{pool}/{pr}'] = st
            sels[pr] = s
        key = f'lr_separate/{pool}'
        res['ocp'][key] = dict(selection=sels, test_official=clf_metrics(trials, prob, te & trials.official.values),
                               test_all=clf_metrics(trials, prob, te), human=human_metrics(trials, prob))
        preds.append(pd.DataFrame(dict(uid=trials.uid, task='ocp', head='lr_separate', pool=pool,
                                       layer=trials.property.map({p: sels[p]['layer'] for p in props}).values,
                                       hparam=trials.property.map({p: sels[p]['hparam'] for p in props}).values, y=y_ocp, pred=prob)))
    log('LR done', round(time.time() - t0, 1), 's')
    sb = sel_u['best']
    cand = sorted({min(max(sb['layer'] + d, 0), L - 1) for d in (-1, 0, 1)})
    mlp_curves = {}
    for l in cand:
        X = layer_X(G, M, sb['pool'], l, dev)
        fits, evals, seeds, keys = [], [], [], []
        for seed in MLP_SEEDS:
            for k in range(5):
                fits.append(rows_all[folds[rows_all] != k]); evals.append(rows_all[folds[rows_all] == k])
                seeds.append(seed * 10 + k); keys.append((seed, k))
        hist, _ = rl.train_mlp_batched(X, fits, evals, y_ocp, seeds, a.mlp_epochs)
        per_epoch = np.array([[rl.auroc(y_ocp[evals[b]], h[e]) for e in range(a.mlp_epochs)]
                              for b, h in enumerate([hh.cpu().numpy() for hh in hist])])
        mlp_curves[l] = per_epoch.mean(0)
        for e in range(a.mlp_epochs):
            curves.append(dict(task='ocp', head='mlp', pool=sb['pool'], layer=l, hparam=e + 1, cv=mlp_curves[l][e]))
        log('MLP CV layer', l, round(time.time() - t0, 1), 's')
    bl, be = max(((l, int(np.argmax(c))) for l, c in mlp_curves.items()), key=lambda x: mlp_curves[x[0]][x[1]])
    X = layer_X(G, M, sb['pool'], bl, dev)
    everything = np.arange(len(trials))
    hist, states = rl.train_mlp_batched(X, [rows_all] * len(MLP_SEEDS), [everything] * len(MLP_SEEDS), y_ocp, MLP_SEEDS, be + 1)
    probs = [h[-1].cpu().numpy() for h in hist]
    for seed, st in zip(MLP_SEEDS, states):
        heads[f'mlp/seed{seed}'] = st
    prob = np.mean(probs, 0)
    s = dict(cv=float(mlp_curves[bl][be]), pool=sb['pool'], layer=int(bl), epochs=be + 1, candidates=cand)
    res['ocp']['mlp/ensemble'] = dict(selection=s, test_official=clf_metrics(trials, prob, te & trials.official.values),
                                      test_all=clf_metrics(trials, prob, te), human=human_metrics(trials, prob),
                                      per_seed_official_acc=[float(((p[te & trials.official.values] >= .5) ==
                                                                    y_ocp[te & trials.official.values]).mean()) for p in probs])
    preds.append(pd.DataFrame(dict(uid=trials.uid, task='ocp', head='mlp', pool=sb['pool'], layer=bl, hparam=be + 1, y=y_ocp, pred=prob)))
    for si, p in enumerate(probs):
        preds.append(pd.DataFrame(dict(uid=trials.uid, task='ocp', head=f'mlp_seed{MLP_SEEDS[si]}', pool=sb['pool'], layer=bl,
                                       hparam=be + 1, y=y_ocp, pred=p)))
    log('MLP done', round(time.time() - t0, 1), 's')
    for task, (mask_col, ycol) in REG_TASKS.items():
        res[task] = {}
        y = trials[ycol].values.astype(np.float64)
        sel = ro if mask_col is None else ro & trials[mask_col].values
        tsel = te if mask_col is None else te & trials[mask_col].values
        rows = np.flatnonzero(sel)
        for pool, s in best_per_pool(reg_scores[task], ridge=True).items():
            X = layer_X(G, M, s['pool'], s['layer'], dev)
            pred, st = ridge_refit(X, np.nan_to_num(y), rows, s['hparam'])
            heads[f'{task}/ridge/{pool}'] = st
            res[task][f'ridge/{pool}'] = dict(selection=s, test_all=reg_metrics(trials, pred, y, tsel),
                                              test_official=reg_metrics(trials, pred, y, tsel & trials.official.values))
            keep = (sel | tsel)
            preds.append(pd.DataFrame(dict(uid=trials.uid[keep], task=task, head='ridge', pool=pool, layer=s['layer'],
                                           hparam=s['hparam'], y=y[keep], pred=pred[keep])))
    pd.DataFrame(curves).to_parquet(out / 'cv_curves.parquet')
    pr = pd.concat(preds, ignore_index=True)
    pr = pr.merge(trials[['uid', 'split', 'set', 'official', 'scenario', 'property']], on='uid', how='left')
    pr.to_parquet(out / 'preds.parquet')
    torch.save(heads, out / 'heads.pt')
    res['wall_s'] = round(time.time() - t0, 1)
    (out / 'readout.json').write_text(json.dumps(res, indent=1, default=float))
    (out / 'READOUT_DONE.json').write_text(json.dumps(dict(finished=time.ctime(), wall_s=res['wall_s']), indent=1))
    log('DONE', out, res['wall_s'], 's')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
