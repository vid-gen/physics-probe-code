"""Native-predictor interventions, step 2 (one queue task per scene x seed x edited variable): token-level LEACE edits of the V-JEPA 2.1-L
context tokens, re-run the native predictor, read the frozen heads.

  python edit.py --scene rotation --seed 91801 --var omega_terminal [--iters 100] [--batch 4] [--limit-test N]

Eraser: rank-1 LEACE fitted on ALL context tokens of the dev (train+val) videos, every token labelled with its video's
value of --var (core.TokenStats.fit; same a/b algebra as edit_math.LeaceBasis), applied identically to every token.
Conditions (test videos only):
  erase dose s : z - s * comp(z)                                   s in DOSES (0 = unedited baseline)
  swap  dose s : z + s * (comp(z_donor) - comp(z))  (token-wise, same token index; donor = pooled-feature interventions rule: inside each
                 test group sort by --var, pair lowest<->highest and 2nd<->3rd)
  controls (role param/state only, dose 1, --iters iterations each; pooled-feature interventions definitions at token level):
    random_full     : random unit direction in R^1024; every token's delta rescaled to the norm of the real LEACE delta
    random_support  : same inside the dev token-covariance support (LeaceBasis rule; reported rank)
    random_pc16     : same inside the top-16 principal directions of the dev token covariance (extra, closest analogue
                      of pooled-feature interventions's 16-d PCA space)
    label_shuffle   : LEACE fitted on labels permuted within dev groups
Readouts (frozen, heads.py): future heads on pooled predicted tokens; ctx heads (every scene variable) on pooled edited z.
Outputs RES/edits/<scene>_<seed>/<var>/{preds.npz, summary.json, DONE}.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import core as C


def load_head(path):
    with np.load(path, allow_pickle=False) as d:
        h = {k: d[k] for k in d.files}
    h['variant'] = str(h['variant'])
    h['intercept'] = float(h['intercept'])
    return h


def donor_pairs(values, groups):
    donor = np.zeros(len(values), dtype=int)
    ties = 0
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        assert len(ix) == 4, (g, len(ix))
        ties += int(len(np.unique(values[ix])) < 4)
        order = ix[np.argsort(values[ix], kind='stable')]
        donor[order] = order[::-1]
    assert np.array_equal(donor[donor], np.arange(len(values)))
    return donor, ties


def group_boot(fn, groups, seed, reps=1000):
    rng = np.random.default_rng(seed)
    units = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = []
    for _ in range(reps):
        ix = np.concatenate([units[j] for j in rng.integers(len(units), size=len(units))])
        v = fn(ix)
        if v is not None:
            vals.append(v)
    return np.quantile(vals, [.025, .975]).tolist() if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--var', required=True)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--limit-test', type=int, default=None, help='smoke only')
    ap.add_argument('--weights', default='obj', choices=['obj', 'all'], help='token weights of the LEACE statistics')
    ap.add_argument('--apply', default='all', choices=['all', 'objonly', 'covw', 'clscenter', 'clsleace', 'auto'],
                    help='how the (same) eraser is applied per token: all = every token, centred on the weighted mean (v1); '
                         'objonly = only tokens with object coverage > 0; covw = edit strength x token coverage; '
                         'clscenter = every token, background tokens (coverage 0) centred on the dev background mean; '
                         'clsleace = two class-specific LEACE erasers (object tokens: coverage-weighted statistics; '
                         'background tokens (coverage 0): their own statistics), each applied only to its own class')
    ap.add_argument('--out-root', default=None, help='results root under RES (default edits / edits_alltok)')
    ap.add_argument('--dose-controls', type=int, default=0,
                    help='per-dose controls: N paired draws per dose (erase 0.25/0.5/0.75/1): norm-matched random_full directions '
                         '(same N directions at every dose) + N shuffled-label erasers (global permutation for signed '
                         'omega_terminal, within-group otherwise); replaces the normal condition list')
    ap.add_argument('--shuffle-draws', type=int, default=None, help='per-dose controls: shuffled-label draws per dose (default = --dose-controls)')
    ap.add_argument('--shuffle-mode', default='auto', choices=['auto', 'global', 'within'],
                    help='per-dose controls shuffled-label control: auto = global for signed omega, within-group otherwise')
    ap.add_argument('--doses', default=None, help='per-dose controls: comma list subset of 0.25,0.5,0.75,1 (paired draws stay identical)')
    ap.add_argument('--test-subset', type=int, default=0,
                    help='per-dose controls: use a fixed random subset of K test videos (rng default_rng(20261106), sorted)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if args.apply == 'auto':
        import json
        args.apply = json.loads((C.RES / 'apply_choice.json').read_text())['chosen']
    import torch
    torch.set_num_threads(4)
    dev_ = 'cuda'
    spec = C.SCENES[args.scene]
    role = spec['vars'][args.var]
    root = args.out_root or ('edits' if args.weights == 'obj' else 'edits_alltok')
    out = Path(args.out) if args.out else C.RES / root / f'{args.scene}_{args.seed}' / args.var
    out.mkdir(parents=True, exist_ok=True)
    (out / 'DONE').unlink(missing_ok=True)
    t0 = time.time()
    rows = C.label_rows(args.scene)
    tr, va, te = C.split_masks(rows, args.seed)
    dv = tr | va
    eid = np.array([r['episode_id'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    Y = {v: np.array([r[v] for r in rows], float) for v in list(spec['vars']) + spec['future']}

    def load(ix):
        recs = [torch.load(C.FEAT / args.scene / f'{e}.pt', mmap=True, weights_only=True) for e in eid[ix]]
        assert all(r['episode_id'] == e for r, e in zip(recs, eid[ix]))
        return recs

    dev_recs = load(np.flatnonzero(dv))
    stats = C.TokenStats([r['z'] for r in dev_recs], None if args.weights == 'all' else [r['cov_ctx'] for r in dev_recs],
                         device=dev_)
    mean_bg = None
    stats_bg = None
    if args.apply == 'clsleace':
        stats_bg = C.TokenStats([r['z'] for r in dev_recs], [(r['cov_ctx'] == 0).float() for r in dev_recs], device=dev_)
    if args.apply == 'clscenter':
        sb, nb = 0., 0
        for r in dev_recs:
            m = r['cov_ctx'].to(dev_) == 0
            sb = sb + r['z'].to(dev_).double()[m].sum(0)
            nb += int(m.sum())
        mean_bg = sb / nb
    del dev_recs
    hdir = C.RES / 'heads' / f'{args.scene}_{args.seed}'
    fut_heads = {t: load_head(hdir / f'future__{t}.npz') for t in spec['future']}
    ctx_heads = {v: load_head(hdir / f'ctx__{v}.npz') for v in spec['vars']}

    te_ix = np.flatnonzero(te)
    if args.limit_test:
        te_ix = te_ix[:args.limit_test]
    if args.test_subset:
        te_ix = np.sort(np.random.default_rng(20261106).choice(te_ix, args.test_subset, replace=False))
    te_recs = load(te_ix)
    zt = torch.stack([r['z'] for r in te_recs]).to(dev_)
    cov = torch.stack([r['cov_ctx'] for r in te_recs]).to(dev_)
    last = cov.reshape(len(te_ix), C.TT, -1)[:, -1]
    base_pool_saved = {k: torch.stack([r['pred_pool'][k] for r in te_recs]).numpy() for k in C.PRED_POOLS}
    del te_recs
    n = len(te_ix)
    gte = groups[te_ix]
    yv = Y[args.var]
    donor, ties = (donor_pairs(yv[te_ix], gte) if not (args.limit_test or args.test_subset)
                   else (np.arange(n)[::-1].copy(), 0))

    donor_t = torch.as_tensor(donor, device=dev_)
    def fit_er(y):
        o = stats.fit(y)
        if args.apply != 'clsleace' or o is None:
            return o
        bgr = stats_bg.fit(y)
        return (o, bgr) if bgr is not None else None

    def check_er(er, y):
        if args.apply != 'clsleace':
            return stats.check(er, y)
        r1, ab1 = stats.check(er[0], y)
        r2, ab2 = stats_bg.check(er[1], y)
        return max(r1, r2), min(ab1, ab2)

    eraser = fit_er(yv[dv])
    assert eraser is not None, 'label has no covariance with tokens'
    ratio, ab = check_er(eraser, yv[dv])
    _parts = eraser if args.apply == 'clsleace' else (eraser,)
    C.save_npz(out / 'eraser.npz', apply=np.array(args.apply), weights=np.array(args.weights), var=np.array(args.var),
               **{f'{nm}_{k}': t.cpu().numpy() for nm, part in zip(('obj', 'bg'), _parts) for k, t in zip(('mean', 'a', 'b'), part)},
               note=np.array('component(x) = ((x - mean) @ a) b^T; clsleace: obj_* for tokens with coverage > 0, bg_* for coverage 0; '
                             'objonly/covw multiply by (coverage>0)/coverage; clscenter centres coverage-0 tokens on the dev background mean'))
    rng = np.random.default_rng(args.seed)
    d = stats.mean.shape[0]
    top16 = stats.V[:, -16:]

    if args.apply == 'objonly':
        fac = (cov > 0).double()
    elif args.apply == 'covw':
        fac = cov.double()
    else:
        fac = torch.ones_like(cov, dtype=torch.float64)

    def center(er, ix):
        if args.apply == 'clscenter':
            return torch.where((cov[ix] > 0)[..., None], er[0], mean_bg)
        if args.apply == 'clsleace':
            return torch.where((cov[ix] > 0)[..., None], er[0][0], er[1][0])
        return er[0]

    def comp(er, ix):
        """per-token concept component of test rows ix (apply rule included), fp64 (len(ix), 9216, 1024)"""
        x = zt[ix].double()
        if args.apply == 'clsleace':
            obj = (cov[ix] > 0)[..., None]
            co = (((x - er[0][0]) @ er[0][1]))[..., None] * er[0][2]
            cb = (((x - er[1][0]) @ er[1][1]))[..., None] * er[1][2]
            return torch.where(obj, co, cb)
        _, a, b = er
        return (fac[ix] * ((x - center(er, ix)) @ a))[..., None] * b

    def norm_match(delta, ref):
        """per token: direction of delta, norm of ref (zero where either is zero)"""
        nd = delta.norm(dim=-1, keepdim=True)
        return torch.where(nd > 0, delta / nd.clamp_min(1e-30), torch.zeros_like(delta)) * ref.norm(dim=-1, keepdim=True)

    def make_erase(er, s):
        return lambda ix: (zt[ix].double() - s * comp(er, ix)).float()

    def make_swap(er, s):
        return lambda ix: (zt[ix].double() + s * (comp(er, donor_t[ix]) - comp(er, ix))).float()

    def make_erase_nm(er, ref_er, s):
        return lambda ix: (zt[ix].double() - s * norm_match(comp(er, ix), comp(ref_er, ix))).float()

    def make_swap_nm(er, ref_er, s):
        return lambda ix: (zt[ix].double() + s * norm_match(comp(er, donor_t[ix]) - comp(er, ix),
                                                             comp(ref_er, donor_t[ix]) - comp(ref_er, ix))).float()

    def make_rand_erase(direction, s=1.):
        def f(ix):
            x = zt[ix].double()
            ref = -s * comp(eraser, ix)
            src = x - center(eraser, ix)
            out_ = []
            for k in range(len(ix)):
                out_.append(x[k] - C.random_delta(src[k], ref[k], direction))
            return torch.stack(out_).float()
        return f

    def make_rand_swap(direction):
        def f(ix):
            x = zt[ix].double()
            xd = zt[donor_t[ix]].double()
            ref = comp(eraser, donor_t[ix]) - comp(eraser, ix)
            out_ = []
            for k in range(len(ix)):
                out_.append(x[k] + C.random_delta(xd[k] - x[k], ref[k], direction))
            return torch.stack(out_).float()
        return f

    def unit(v):
        v = torch.as_tensor(v, dtype=torch.float64, device=dev_)
        return v / v.norm()

    conds = [('baseline', 'none', 0., -1, lambda ix: zt[ix])]
    for s in C.DOSES[1:]:
        conds.append((f'erase_{s:g}', 'erase', s, -1, make_erase(eraser, s)))
    for s in C.DOSES[1:]:
        conds.append((f'swap_{s:g}', 'swap', s, -1, make_swap(eraser, s)))
    if role == 'irrelevant':
        pvar = [v for v, r in spec['vars'].items() if r == 'param'][0]
        per = fit_er(Y[pvar][dv])
        for s in C.DOSES[1:]:
            conds.append((f'erasenm_{s:g}', 'erasenm', s, -1, make_erase_nm(eraser, per, s)))
        for s in C.DOSES[1:]:
            conds.append((f'swapnm_{s:g}', 'swapnm', s, -1, make_swap_nm(eraser, per, s)))
    shuffle_info = []
    if role in C.CONTROL_ROLES:
        devg = groups[dv]
        for it in range(args.iters):
            for kind in ('random_full', 'random_support', 'random_pc16'):
                for op in ('erase', 'swap'):
                    if kind == 'random_full':
                        dirn = unit(rng.normal(size=d))
                    elif kind == 'random_support':
                        dirn = unit(stats.V.cpu().numpy() @ rng.normal(size=stats.rank))
                    else:
                        dirn = unit(top16.cpu().numpy() @ rng.normal(size=16))
                    conds.append((f'{kind}_{op}_{it}', f'{kind}_{op}', 1., it,
                                  make_rand_erase(dirn) if op == 'erase' else make_rand_swap(dirn)))
            sh = yv[dv].copy()
            for g in np.unique(devg):
                ix = np.flatnonzero(devg == g)
                sh[ix] = rng.permutation(sh[ix])
            null = fit_er(sh)
            shuffle_info.append(None if null is None else check_er(null, sh)[0])
            if null is not None:
                conds.append((f'label_shuffle_erase_{it}', 'label_shuffle_erase', 1., it, make_erase(null, 1.)))
                conds.append((f'label_shuffle_swap_{it}', 'label_shuffle_swap', 1., it, make_swap(null, 1.)))
            if args.apply != 'all':
                gnull = fit_er(rng.permutation(yv[dv]))
                if gnull is not None:
                    conds.append((f'label_shuffle_global_erase_{it}', 'label_shuffle_global_erase', 1., it, make_erase(gnull, 1.)))
                    conds.append((f'label_shuffle_global_swap_{it}', 'label_shuffle_global_swap', 1., it, make_swap(gnull, 1.)))
    if args.dose_controls or args.shuffle_draws:
        doses = C.DOSES[1:] if not args.doses else [float(x) for x in args.doses.split(',')]
        nshuf = args.dose_controls if args.shuffle_draws is None else args.shuffle_draws
        conds = [('baseline', 'none', 0., -1, lambda ix: zt[ix])]
        conds += [(f'erase_{s:g}', 'erase', s, -1, make_erase(eraser, s)) for s in doses]
        glob_shuffle = args.var == 'omega_terminal' if args.shuffle_mode == 'auto' else args.shuffle_mode == 'global'
        devg = groups[dv]
        shuffle_info = []
        for it in range(max(args.dose_controls, nshuf)):
            dirn = unit(rng.normal(size=d))
            if it < args.dose_controls:
                for s in doses:
                    conds.append((f'random_full_erase_d{s:g}_{it}', f'random_full_erase_d{s:g}', s, it, make_rand_erase(dirn, s)))
            if it >= nshuf:
                continue
            if glob_shuffle:
                sh = rng.permutation(yv[dv])
            else:
                sh = yv[dv].copy()
                for g in np.unique(devg):
                    ix = np.flatnonzero(devg == g)
                    sh[ix] = rng.permutation(sh[ix])
            null = fit_er(sh)
            shuffle_info.append(None if null is None else check_er(null, sh)[0])
            if null is not None:
                kname = 'label_shuffle_global' if glob_shuffle else 'label_shuffle'
                for s in doses:
                    conds.append((f'{kname}_erase_d{s:g}_{it}', f'{kname}_erase_d{s:g}', s, it, make_erase(null, s)))
    print(f'{args.scene} {args.seed} {args.var} role={role} n_test={n} conds={len(conds)} ratio={ratio:.2e} '
          f'a.b={ab:.6f} rank={stats.rank} cond={stats.cond:.3g} setup {time.time() - t0:.0f}s', flush=True)

    nc = len(conds)
    fut = {t: np.full((nc, n), np.nan) for t in spec['future']}
    ctx = {v: np.full((nc, n), np.nan) for v in spec['vars']}
    dnorm = np.full((nc, n), np.nan)
    keep_pool = {}
    batches = [np.arange(i, min(i + args.batch, n)) for i in range(0, n, args.batch)]
    for ci, (name, kind, s, it, fn) in enumerate(conds):
        pools_c = {k: [] for k in C.PRED_POOLS}
        ctxp_c = {k: [] for k in C.CTX_POOLS}
        for ix in batches:
            ixt = torch.as_tensor(ix, device=dev_)
            ze = fn(ixt)
            dnorm[ci, ix] = (ze.double() - zt[ixt].double()).norm(dim=-1).mean(-1).cpu().numpy()
            p = C.predict(C_PRED[0], ze)
            for k, v in C.pool_pred(p, last[ixt]).items():
                pools_c[k].append(v.double().cpu().numpy())
            for k, v in C.pool_ctx(ze, cov[ixt]).items():
                ctxp_c[k].append(v.double().cpu().numpy())
        pools_c = {k: np.concatenate(v) for k, v in pools_c.items()}
        ctxp_c = {k: np.concatenate(v) for k, v in ctxp_c.items()}
        if ci == 0:
            base_rerun_diff = {k: float(np.max(np.abs(pools_c[k] - base_pool_saved[k])) / np.std(base_pool_saved[k]))
                               for k in C.PRED_POOLS}
            print('baseline re-run vs stored pooled (max|d|/std):', base_rerun_diff, flush=True)
            assert max(base_rerun_diff.values()) < 1e-3, base_rerun_diff
        for t, h in fut_heads.items():
            fut[t][ci] = C.head_predict(h, pools_c[h['variant']])
        for v, h in ctx_heads.items():
            ctx[v][ci] = C.head_predict(h, ctxp_c[h['variant']])
        if it < 0:
            for t, h in fut_heads.items():
                keep_pool[f'{name}__{t}'] = pools_c[h['variant']].astype(np.float32)
        if ci % 50 == 0 or ci == nc - 1:
            print(f'cond {ci + 1}/{nc} {name} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB', flush=True)

    names = [c[0] for c in conds]
    if args.dose_controls or args.shuffle_draws:
        kinds = np.array([c[1] for c in conds])
        res = dict(scene=args.scene, seed=args.seed, var=args.var, role=role, n_test=n, apply=args.apply,
                   test_subset=[str(e) for e in eid[te_ix]] if args.test_subset else 'all',
                   draws=args.dose_controls, eraser=dict(token_cov_ratio_after=ratio, a_dot_b=ab),
                   label_shuffle_cov_ratio_max=max([x for x in shuffle_info if x is not None], default=None),
                   future={}, ctx_own={}, seconds=time.time() - t0)
        for t in spec['future']:
            y = Y[t][te_ix]
            base = fut[t][0]
            b2 = C.r2(y, base)
            r = dict(baseline_r2=b2, doses={})
            for s in doses:
                real = C.r2(y, fut[t][names.index(f'erase_{s:g}')])
                rec = dict(real_r2=real, real_drop=b2 - real)
                for k in sorted(set(kinds)):
                    if k.endswith(f'_d{s:g}'):
                        rr = np.array([C.r2(y, fut[t][i]) for i in np.flatnonzero(kinds == k)])
                        rec[k.rsplit('_d', 1)[0]] = dict(n=len(rr), r2_mean=float(rr.mean()),
                                                         r2_sd=float(rr.std(ddof=1)) if len(rr) > 1 else None,
                                                         drop_mean=float(b2 - rr.mean()),
                                                         r2_median=float(np.median(rr)), drop_median=float(b2 - np.median(rr)),
                                                         r2_q05_q95=np.quantile(rr, [.05, .95]).tolist(),
                                                         as_damaging_fraction=(1 + int(np.sum(rr <= real))) / (len(rr) + 1))
                r['doses'][f'{s:g}'] = rec
            res['future'][t] = r
        y = Y[args.var][te_ix]
        res['ctx_own'] = dict(baseline_r2=C.r2(y, ctx[args.var][0]), doses={})
        for s in doses:
            rec = dict(real_r2=C.r2(y, ctx[args.var][names.index(f'erase_{s:g}')]))
            for k in sorted(set(kinds)):
                if k.endswith(f'_d{s:g}'):
                    rec[k.rsplit('_d', 1)[0] + '_r2_median'] = float(np.median([C.r2(y, ctx[args.var][i]) for i in np.flatnonzero(kinds == k)]))
            res['ctx_own']['doses'][f'{s:g}'] = rec
        C.save_npz(out / 'preds.npz', cond_names=np.array(names), cond_kind=kinds, cond_dose=np.array([c[2] for c in conds]),
                   cond_iter=np.array([c[3] for c in conds]), test_episode_id=eid[te_ix], test_group=gte,
                   delta_norm=dnorm, **{f'truth__{k}': Y[k][te_ix] for k in Y}, **{f'fut__{t}': a for t, a in fut.items()},
                   **{f'ctx__{v}': a for v, a in ctx.items()})
        C.dump(out / 'summary.json', res)
        if not args.limit_test:
            (out / 'DONE').write_text(time.strftime('%F %T') + '\n')
        for t, r in res['future'].items():
            print(t, {s: (round(v['real_drop'], 3), {k: round(x['drop_median'], 3) for k, x in v.items() if isinstance(x, dict)})
                      for s, v in r['doses'].items()}, flush=True)
        print('seconds', round(res['seconds']))
        return
    kinds = np.array([c[1] for c in conds])
    res = dict(scene=args.scene, seed=args.seed, var=args.var, role=role, n_test=n, test_groups=len(np.unique(gte)),
               eraser=dict(weights=args.weights, apply=args.apply, n_tok_positive_weight=stats.n_tok_pos, token_cov_ratio_after=ratio, a_dot_b=ab, support_rank=stats.rank, cov_condition=stats.cond,
                           n_dev_videos=int(dv.sum()), n_dev_tokens=stats.n_tok),
               donor_ties_groups=ties, iters=args.iters if role in C.CONTROL_ROLES else 0,
               label_shuffle_cov_ratio_max=max([x for x in shuffle_info if x is not None], default=None),
               heads={t: dict(variant=h['variant']) for t, h in fut_heads.items()}, baseline_rerun_vs_stored=base_rerun_diff,
               future={}, ctx={}, mean_token_delta_norm={})
    for ci, nm in enumerate(names):
        if conds[ci][3] < 0:
            res['mean_token_delta_norm'][nm] = float(dnorm[ci].mean())
    for t in spec['future']:
        y = Y[t][te_ix]
        base = fut[t][0]
        r = dict(baseline_r2=C.r2(y, base), conditions={}, controls={})
        for ci, nm in enumerate(names):
            if conds[ci][3] >= 0:
                continue
            p = fut[t][ci]
            rec = dict(r2=C.r2(y, p), drop=None if C.r2(y, p) is None else r['baseline_r2'] - C.r2(y, p),
                       mean_abs_change=float(np.mean(np.abs(p - base))), mean_change=float(np.mean(p - base)))
            if conds[ci][1] in ('swap', 'swapnm'):
                rec.update(C.swap_metrics(y, base, p, donor))
                dy = y[donor] - y
                rec['redirect_slope'] = float(np.sum((p - base) * dy) / max(np.sum(dy * dy), 1e-18))
            r['conditions'][nm] = rec
        e1 = fut[t][names.index('erase_1')]
        s1 = fut[t][names.index('swap_1')]
        r['erase1_drop_ci95'] = group_boot(lambda ix: (C.r2(y[ix], base[ix]) - C.r2(y[ix], e1[ix]))
                                           if C.r2(y[ix], base[ix]) is not None else None, gte, args.seed + 22)
        r['swap1_donor_mae_improvement_ci95'] = group_boot(
            lambda ix: float(np.mean(abs(base[ix] - y[donor[ix]])) - np.mean(abs(s1[ix] - y[donor[ix]]))), gte, args.seed + 22)
        actual_r2 = C.r2(y, e1)
        actual_swap = C.swap_metrics(y, base, s1, donor)
        for kind in sorted(set(k.rsplit('_', 1)[0] for k in kinds if k.startswith(('random', 'label')))):
            ke, ks = np.flatnonzero(kinds == f'{kind}_erase'), np.flatnonzero(kinds == f'{kind}_swap')
            er2 = np.array([C.r2(y, fut[t][i]) for i in ke])
            sm = [C.swap_metrics(y, base, fut[t][i], donor) for i in ks]
            r['controls'][kind] = dict(
                n=len(ke), erased_r2_median=float(np.median(er2)), erased_r2_q05_q95=np.quantile(er2, [.05, .95]).tolist(),
                erasure_more_damaging_fraction=(1 + int(np.sum(er2 <= actual_r2))) / (len(er2) + 1),
                swap_donor_mae_median=float(np.median([m['donor_mae'] for m in sm])),
                swap_at_least_as_good_fraction=(1 + sum(m['donor_mae'] <= actual_swap['donor_mae'] for m in sm)) / (len(sm) + 1),
                swap_direction_accuracy_median=float(np.median([m['direction_accuracy'] for m in sm if m['direction_accuracy'] is not None])),
                mean_token_delta_norm_erase=float(np.mean(dnorm[ke])), mean_token_delta_norm_swap=float(np.mean(dnorm[ks])))
        res['future'][t] = r
    for v in spec['vars']:
        y = Y[v][te_ix]
        base = ctx[v][0]
        r = dict(baseline_r2=C.r2(y, base), conditions={})
        for ci, nm in enumerate(names):
            if conds[ci][3] < 0:
                r['conditions'][nm] = dict(r2=C.r2(y, ctx[v][ci]))
        for kind in sorted(set(k.rsplit('_', 1)[0] for k in kinds if k.startswith(('random', 'label')))):
            ke = np.flatnonzero(kinds == f'{kind}_erase')
            r['conditions'][f'{kind}_erase_median'] = dict(r2=float(np.median([C.r2(y, ctx[v][i]) for i in ke])))
        res['ctx'][v] = r
    res['seconds'] = time.time() - t0
    C.save_npz(out / 'preds.npz', cond_names=np.array(names), cond_kind=kinds,
               cond_dose=np.array([c[2] for c in conds]), cond_iter=np.array([c[3] for c in conds]),
               test_episode_id=eid[te_ix], test_group=gte, donor=donor, delta_norm=dnorm,
               **{f'truth__{k}': Y[k][te_ix] for k in Y}, **{f'fut__{t}': a for t, a in fut.items()},
               **{f'ctx__{v}': a for v, a in ctx.items()}, **{f'pool__{k}': a for k, a in keep_pool.items()})
    C.dump(out / 'summary.json', res)
    if not args.limit_test:
        (out / 'DONE').write_text(time.strftime('%F %T') + '\n')
    for t in spec['future']:
        c = res['future'][t]['conditions']
        print(t, 'base', round(res['future'][t]['baseline_r2'], 3), 'erase1', round(c['erase_1']['r2'], 3),
              'swap1 dir', c['swap_1']['direction_accuracy'], 'slope', round(c['swap_1']['redirect_slope'], 3), flush=True)
    print('ctx own', args.var, res['ctx'][args.var]['baseline_r2'], '->', res['ctx'][args.var]['conditions']['erase_1']['r2'])


C_PRED = []

if __name__ == '__main__':
    import torch
    _enc, _pred = C.load_student()
    del _enc
    C_PRED.append(_pred)
    main()
