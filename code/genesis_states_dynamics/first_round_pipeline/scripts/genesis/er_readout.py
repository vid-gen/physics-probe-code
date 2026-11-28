"""(Original non-English docstring omitted in the public release.)"""
import os
import argparse, json, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, (os.environ.get('CODE_ROOT', '<CODE_ROOT>') + '/first_round_pipeline/src'))
import numpy as np
from mass_probe.genesis import data as D, store as S, readout_bridge as RB

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--stage', required=True, choices=['e0', 'sigma', 'e1', 'e2', 'e3', 'e4'])
ap.add_argument('--tasks', nargs='+', default=D.TASKS)
ap.add_argument('--ref', choices=['sigstar', 'full'], default=None)
ap.add_argument('--group', default=None)
ap.add_argument('--e0-group', default='e0')
args = ap.parse_args()
stop = S.StopFlag()
S.write_pid('readout', f'{args.model}_{args.stage}')
RB.pkg()
log = lambda **kw: print(json.dumps(dict(t=time.strftime('%H:%M:%S'), model=args.model, stage=args.stage, **kw), ensure_ascii=False), flush=True)


def has_sigma(axis):
    return any(S.parse_axis(a)[0] is not None for a in axis)


def main_key(task):
    return S.feature_key(task, 'ordered')


def select_sigma(task, axis):
    """(Original non-English docstring omitted in the public release.)"""
    sig_of = {i + 1: S.parse_axis(a)[0] for i, a in enumerate(axis)}
    sigmas = sorted({s for s in sig_of.values()}, key=lambda s: S.SIGMA_GRID[s])
    votes = {s: 0 for s in sigmas}; ratios = {s: [] for s in sigmas}; detail = []
    for seed in D.SEEDS:
        d = RB.run_dir(args.model, task, seed, main_key(task))
        for target in RB.pkg()['R'].TARGETS[task]:
            s = json.loads((d / target / 'summary.json').read_text())
            if s['status'] != 'complete':
                continue
            chosen = sig_of[s['setting']['layer']]; votes[chosen] += 1
            grid = json.loads((d / target / 'validation_grid.json').read_text())
            best = {sg: min(g['val_loss'] for g in grid if sig_of[g['layer']] == sg) for sg in sigmas}
            lo = min(best.values())
            for sg in sigmas:
                ratios[sg].append(best[sg] / lo if lo > 0 else 1.0)
            detail.append(dict(seed=seed, target=target, sigma=chosen, layer=s['setting']['layer']))
    top = max(votes.values())
    tied = [s for s in sigmas if votes[s] == top]
    pick = min(tied, key=lambda s: (np.mean(ratios[s]), S.SIGMA_GRID[s]))
    return pick, dict(votes=votes, mean_val_ratio={s: float(np.mean(v)) for s, v in ratios.items()}, tied=tied, selections=detail)


def check_selected(task, axis):
    """(Original non-English docstring omitted in the public release.)"""
    if has_sigma(axis):
        want = S.selected_sigma(args.model, task)
        got = {S.parse_axis(a)[0] for a in axis}
        assert got == {want}, f'{task}: e12 特征的 σ {got} ≠ selected_sigma {want}'


def ref_subdir(axis):
    ref = args.ref or ('sigstar' if has_sigma(axis) else 'full')
    return 'readouts_sigstar' if ref == 'sigstar' else 'readouts'


PICKS = {}
if args.stage == 'sigma':
    for task in args.tasks:
        rows = D.load_manifest(task)
        _, axis = S.load_features(args.model, rows[:1], main_key(task), group=args.group or args.e0_group)
        if not has_sigma(axis):
            continue
        PICKS[task] = select_sigma(task, axis)
    if PICKS:
        import fcntl
        with open(S.LOG_DIR / 'selected_sigma.json.lock', 'a+') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            allsel = json.loads(S.SELECTED_SIGMA.read_text()) if S.SELECTED_SIGMA.exists() else {}
            merged = dict(allsel.get(args.model, {}))
            merged.update({t: p for t, (p, _) in PICKS.items()})
            allsel[args.model] = {t: merged[t] for t in D.TASKS if t in merged}
            S.dump_json(S.SELECTED_SIGMA, allsel)
        for task, (pick, info) in PICKS.items():
            S.dump_json(S.RESULT_ROOT / args.model / 'selected_sigma_detail' / f'{task}.json', dict(task=task, selected=pick, **info))
        log(event='selected_sigma_written', per_task={t: p for t, (p, _) in PICKS.items()})

for task in args.tasks:
    if stop.requested:
        log(event='stopped_by_signal'); break
    rows = D.load_manifest(task)
    t0 = time.time()
    if args.stage == 'e0':
        for key in [main_key(task), 'ordered_global', 'ordered_delta' if task != 'direction' else 'ordered_target']:
            x, axis = S.load_features(args.model, rows, key, group=args.group or args.e0_group)
            RB.run_readout(args.model, task, x, key, axis=axis)
            log(task=task, key=key, shape=list(x.shape), seconds=round(time.time() - t0, 1))
    elif args.stage == 'sigma':
        if task not in PICKS:
            log(task=task, note='无 σ 维度，跳过'); continue
        pick, info = PICKS[task]
        xs, axs = S.load_features(args.model, rows, main_key(task), group=args.group or args.e0_group, axis_filter=pick)
        RB.run_readout(args.model, task, xs, 'ordered', axis=axs, subdir='readouts_sigstar')
        log(task=task, selected=pick, votes=info['votes'], seconds=round(time.time() - t0, 1))
    elif args.stage == 'e1':
        for mode in ['static', 'terminal']:
            x, axis = S.load_features(args.model, rows, S.feature_key(task, mode), group=args.group or 'e12')
            check_selected(task, axis)
            RB.run_readout(args.model, task, x, mode, axis=axis)
            log(task=task, mode=mode, shape=list(x.shape), seconds=round(time.time() - t0, 1))
    elif args.stage == 'e2':
        for mode in ['shuffle', 'reverse']:
            x, axis = S.load_features(args.model, rows, S.feature_key(task, mode), group=args.group or 'e12')
            check_selected(task, axis)
            RB.run_temporal(args.model, task, mode, x, axis=axis, normal_subdir=ref_subdir(axis))
            log(task=task, mode=mode, ref=ref_subdir(axis), seconds=round(time.time() - t0, 1))
    elif args.stage == 'e3':
        x, axis = S.load_features(args.model, rows, main_key(task), group=args.group or args.e0_group)
        sub = ref_subdir(axis)
        if sub == 'readouts_sigstar':
            x, axis = S.load_features(args.model, rows, main_key(task), group=args.group or args.e0_group,
                                      axis_filter=S.selected_sigma(args.model, task))
        RB.run_mlp(args.model, task, x, normal_subdir=sub, axis=axis)
        log(task=task, ref=sub, shape=list(x.shape), seconds=round(time.time() - t0, 1))
    elif args.stage == 'e4':
        if task not in RB.LEACE_SPECS_USED:
            continue
        x, axis = S.load_features(args.model, rows, 'ordered_target', group=args.group or args.e0_group)
        RB.run_leace(args.model, task, x)
        log(task=task, seconds=round(time.time() - t0, 1))
if stop.requested:
    log(event='stopped_incomplete'); sys.exit(3)
log(event='done')
