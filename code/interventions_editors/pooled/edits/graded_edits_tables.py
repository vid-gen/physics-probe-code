"""Tables and figures of the graded edits from T/results/pooled_interventions/<ds>/<model>/<task>_<seed>_<future>/summary.json
(ds = main, decorrelated).

Outputs T/results/pooled_interventions/:
  per_seed_long_table.csv   ds, model, task, future, seed, edit, variable, kind (leace / random_support / label_shuffle /
                  irrelevant_matched / label_permute_global / exchange), alpha|dose, edited_r2, nontarget_r2, future_r2,
                  future_frac_oracle
  seed_mean_table.csv       3-seed means (+ seed sd of future_frac_oracle)
  fig_graded_deletion_<ds>.{pdf,png}   rows = models, cols = scene x edited variable: fraction of the oracle drop vs alpha
                  (LEACE solid; matched random median dashed with 2.5-97.5% band; label-shuffle LEACE dotted;
                  irrelevant direction norm-matched grey)
  fig_graded_exchange_<ds>.{pdf,png}   same grid, exchange fraction of the oracle vs dose (P/S edits + irrelevant I)
  scatter_decodability.csv, fig_scatter_decodability.{pdf,png}   readability R^2 (all-layer readout protocol,
                  readouts_extra) of the edited variable vs deletion fraction at alpha = 1 (7 models; P/S/I).  This is an
                  earlier exploratory scatter; the published Figure 6(a) uses the pre-edit fixed-readout R^2 instead.
  summary.txt
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'readout'))
import tfeats as TF

OUT = TF.T / 'results/pooled_interventions'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'videomaev2_g', 'qwen3vl_8b_vis', 'vggt_1b', 'ltx25_22b', 'cosmos25_2b']
NICE = {'dinov3_vitl16': 'DINOv3-L', 'vjepa21_vitl': 'V-JEPA2.1-L', 'videomaev2_g': 'VideoMAEv2-g', 'qwen3vl_8b_vis': 'Qwen3-VL-8B',
        'vggt_1b': 'VGGT-1B', 'ltx25_22b': 'LTX-2.5', 'cosmos25_2b': 'Cosmos2.5-2B'}
SYM = {('mass', 'P'): 'm', ('mass', 'S'): 'v', ('friction', 'P'): 'μ', ('friction', 'S'): 'v',
       ('rotation', 'P'): 'c', ('rotation', 'S'): 'ω'}
MAINFUT = {'mass': 'future_displacement', 'friction': 'future_displacement', 'rotation': 'future_angle'}


def FUT(t, e):
    """Main future readout per edit: damping c is evaluated on |future angle| (c does not change the signed angle;
    same decision as experiment B / report_D 4b); omega and the irrelevant variable keep the signed angle."""
    return 'future_angle_abs' if (t, e) == ('rotation', 'P') else MAINFUT[t]


FNICE = {'future_displacement': 'future disp.', 'future_angle': 'future angle', 'future_angle_abs': '|future angle|'}
COL = {'leace': '#2a78d6', 'random_support': '#eb6834', 'label_permute_global': '#1baf7a', 'label_shuffle': '#9a6fd0',
       'irrelevant_matched': '#8a897f'}
LS = {'leace': '-', 'exchange': '-', 'random_support': '--', 'label_permute_global': ':', 'label_shuffle': '-.',
      'irrelevant_matched': '-'}
MIN_BASE = 0.3
LAB = {'leace': 'LEACE', 'random_support': 'random dir. (norm-matched, 100×)', 'label_shuffle': 'within-group label-shuffle LEACE (100×; not null)',
       'label_permute_global': 'global label-permutation LEACE (100×)',
       'irrelevant_matched': 'irrelevant dir. (norm-matched)'}
MARK = ['o', 's', 'X', '^', 'D', 'v', 'P']
INK, MUTED, GRID, BG = '#0b0b0b', '#52514e', '#eeede9', '#fcfcfb'


def frac(b, e, o):
    return None if None in (b, e, o) or abs(b - o) < 1e-12 else (b - e) / (b - o)


def collect(ds):
    long = []
    for model in MODELS:
        for p in sorted((OUT / ds / model).glob('*/summary.json')):
            s = json.loads(p.read_text())
            b, o = s['baseline_future_r2'], s['oracle_future_r2']
            key = dict(ds=ds, model=model, task=s['task'], future=s['future'], seed=s['seed'], qualified=s['future_head_qualified'],
                       baseline_future_r2=b, oracle_future_r2=o)
            pp = p.parent / 'perm_global.json'
            run_perm = json.loads(pp.read_text())['edits'] if pp.exists() else {}
            for tag, e in s['edits'].items():
                k2 = dict(key, edit=tag, variable=e['variable'], nontarget=e['nontarget'])
                bt = e['baseline']
                long.append(dict(k2, kind='baseline', alpha=0.0, edited_r2=bt['edited_r2'], nontarget_r2=bt['nontarget_r2'],
                                 future_r2=bt['future_r2'], future_frac_oracle=0.0))
                for d in e['deletion']:
                    long.append(dict(k2, kind='leace', alpha=d['alpha'], edited_r2=d['edited_r2'], nontarget_r2=d['nontarget_r2'],
                                     future_r2=d['future_r2'], future_frac_oracle=d['future_frac_oracle'],
                                     edited_refit_r2=d.get('edited_refit_r2')))
                    for kind in ('random_support', 'label_shuffle'):
                        c = d.get(kind)
                        if c:
                            long.append(dict(k2, kind=kind, alpha=d['alpha'], edited_r2=c.get('edited_r2_median'),
                                             nontarget_r2=c.get('nontarget_r2_median'), future_r2=c.get('future_r2_median'),
                                             future_frac_oracle=c.get('future_frac_oracle_median'),
                                             frac_q025=frac(b, c.get('future_r2_q975'), o), frac_q975=frac(b, c.get('future_r2_q025'), o),
                                             p_leace_more_damaging=c.get('leace_more_damaging_p'), n=c.get('n')))
                    im = d.get('irrelevant_matched')
                    if im:
                        long.append(dict(k2, kind='irrelevant_matched', alpha=d['alpha'], edited_r2=im['edited_r2'],
                                         nontarget_r2=im['nontarget_r2'], future_r2=im['future_r2'],
                                         future_frac_oracle=im['future_frac_oracle']))
                pg = run_perm.get(tag)
                for d in (pg or {}).get('per_alpha', []):
                    long.append(dict(k2, kind='label_permute_global', alpha=d['alpha'], edited_r2=d.get('edited_r2_median'),
                                     nontarget_r2=d.get('nontarget_r2_median'), future_r2=d.get('future_r2_median'),
                                     future_frac_oracle=d.get('future_frac_oracle_median'), frac_q025=d.get('frac_q025'),
                                     frac_q975=d.get('frac_q975'), p_leace_more_damaging=d.get('leace_more_damaging_p'), n=d.get('n'),
                                     cos_global=pg['abs_cos_whitened_global']['median'] if pg.get('abs_cos_whitened_global') else None,
                                     cos_within=pg['abs_cos_whitened_within_group']['median'] if pg.get('abs_cos_whitened_within_group') else None))
                for d in e['exchange']:
                    long.append(dict(k2, kind='exchange', alpha=d['dose'], edited_r2=d['edited_r2_vs_donor'],
                                     nontarget_r2=d['nontarget_r2'], future_r2=d['future_r2'],
                                     future_frac_oracle=d['future_exchange_frac_oracle'],
                                     edited_direction_acc=d['edited_toward_donor']['direction_accuracy'],
                                     nontarget_change_sd=d['nontarget_mean_abs_change'] / d['nontarget_sd'] if d['nontarget_sd'] else None))
    return long


def mean_rows(long):
    g = defaultdict(list)
    for r in long:
        g[(r['ds'], r['model'], r['task'], r['future'], r['edit'], r['variable'], r['kind'], r['alpha'])].append(r)
    out = []
    for k, rr in g.items():
        rec = dict(zip(['ds', 'model', 'task', 'future', 'edit', 'variable', 'kind', 'alpha'], k), n_seeds=len(rr),
                   qualified_seeds=sum(bool(r['qualified']) for r in rr))
        for f in ('edited_r2', 'nontarget_r2', 'future_r2', 'future_frac_oracle', 'frac_q025', 'frac_q975', 'baseline_future_r2',
                  'oracle_future_r2', 'p_leace_more_damaging', 'edited_direction_acc', 'nontarget_change_sd', 'edited_refit_r2',
                  'cos_global', 'cos_within'):
            v = [r[f] for r in rr if r.get(f) is not None]
            rec[f] = float(np.mean(v)) if v else None
        v = [r['future_frac_oracle'] for r in rr if r.get('future_frac_oracle') is not None]
        rec['future_frac_oracle_seed_sd'] = float(np.std(v)) if len(v) > 1 else None
        out.append(rec)
    base = defaultdict(list)
    for r in long:
        if r['kind'] == 'baseline' and r['edit'] == 'F':
            base[(r['ds'], r['model'], r['task'], r['future'])].append(r['baseline_future_r2'])
    for rec in out:
        b = base.get((rec['ds'], rec['model'], rec['task'], rec['future']))
        rec['cell_baseline_future_r2'] = float(np.mean(b)) if b else None
        rec['interpretable'] = bool(b) and float(np.mean(b)) >= MIN_BASE
    return out


def get(mr, **kw):
    return [r for r in mr if all(r[k] == v for k, v in kw.items())]


def grid_fig(mr, ds, which, path, appendix=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
    cols = [(t, e) for t in ('mass', 'friction', 'rotation') for e in ('P', 'S') if get(mr, ds=ds, task=t)]
    models = [m for m in MODELS if get(mr, ds=ds, model=m)]
    if not cols or not models:
        return
    fig, axes = plt.subplots(len(models), len(cols), figsize=(1.75 * len(cols) + 0.4, 1.35 * len(models) + 0.6), dpi=200,
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor(BG)
    for i, m in enumerate(models):
        for j, (t, e) in enumerate(cols):
            ax = axes[i, j]
            ax.set_facecolor(BG)
            fut = FUT(t, e)
            kinds = (['irrelevant_matched'] + (['label_shuffle'] if appendix else []) + ['label_permute_global', 'random_support', 'leace']
                     if which == 'deletion' else ['exchange'])
            cell = get(mr, ds=ds, model=m, task=t, future=fut, edit=e)
            if cell and not cell[0]['interpretable']:
                ax.set_facecolor('#f0efeb')
                ax.text(0.5, 0.92, f"base R² {cell[0]['cell_baseline_future_r2']:.2f} < {MIN_BASE}: uninterpretable",
                        transform=ax.transAxes, ha='center', va='top', fontsize=5.5, color=MUTED)
            for kind in kinds:
                rr = sorted(get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind=kind), key=lambda r: r['alpha'])
                if which == 'deletion':
                    rr = [dict(alpha=0.0, future_frac_oracle=0.0, frac_q025=0.0, frac_q975=0.0)] + rr
                rr = [r for r in rr if r['future_frac_oracle'] is not None]
                if not rr:
                    continue
                xs, ys = [r['alpha'] for r in rr], [r['future_frac_oracle'] for r in rr]
                if kind in ('random_support', 'label_permute_global') and all(r.get('frac_q025') is not None for r in rr):
                    ax.fill_between(xs, [r['frac_q025'] for r in rr], [r['frac_q975'] for r in rr], color=COL[kind], alpha=0.15, lw=0)
                c = COL['leace'] if kind == 'exchange' else COL[kind]
                ls = LS[kind]
                ax.plot(xs, ys, color=c, lw=2 if kind in ('leace', 'exchange') else 1.2, ls=ls, marker='o' if kind in ('leace', 'exchange') else None, ms=2.5)
                if kind == 'exchange':
                    ri = sorted(get(mr, ds=ds, model=m, task=t, future=fut, edit='I', kind='exchange'), key=lambda r: r['alpha'])
                    ri = [r for r in ri if r['future_frac_oracle'] is not None]
                    if ri:
                        ax.plot([r['alpha'] for r in ri], [r['future_frac_oracle'] for r in ri], color=COL['irrelevant_matched'], lw=1.2)
            ax.axhline(0, color='#c3c2b7', lw=0.6, zorder=0)
            ax.axhline(1, color='#c3c2b7', lw=0.6, ls=':', zorder=0)
            ax.grid(color=GRID, lw=0.4)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(f'{t}: edit {SYM[(t, e)]} → {FNICE[fut]}', fontsize=7, loc='left', color=INK)
            if j == 0:
                ax.set_ylabel(NICE[m], fontsize=7, color=INK)
            if i == len(models) - 1:
                ax.set_xlabel('deletion strength α' if which == 'deletion' else 'exchange dose')
    ax0 = axes[0, 0]
    ax0.set_ylim(-0.3, 1.3)
    if which == 'deletion':
        h = [Line2D([], [], color=COL[k], lw=2 if k == 'leace' else 1.2, ls=LS[k], label=LAB[k])
             for k in ('leace', 'random_support', 'label_permute_global') + (('label_shuffle',) if appendix else ()) + ('irrelevant_matched',)]
    else:
        h = [Line2D([], [], color=COL['leace'], lw=2, label='edited variable exchanged'),
             Line2D([], [], color=COL['irrelevant_matched'], lw=1.2, label='irrelevant variable exchanged')]
    fig.legend(handles=h, loc='lower center', ncol=2 if len(cols) < 4 else 3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.002, 0.55, 'fraction of oracle drop', rotation=90, va='center', fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0.035, 0.09 if len(cols) < 4 else 0.06, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(path.with_suffix('.' + ext), facecolor=BG)
    plt.close(fig)


def scatter(mr, path_csv, path_fig):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    CAT = {'P': '#2a78d6', 'S': '#eb6834', 'I': '#1baf7a'}
    CLS = {'P': 'scene parameter (m, μ, c)', 'S': 'state (v, ω)', 'I': 'irrelevant (end pos./pose)'}
    sc = []
    for r in get(mr, ds='main', kind='leace', alpha=1.0):
        if r['edit'] == 'F' or r['future'] != FUT(r['task'], r['edit']) or not r['interpretable']:
            continue
        vals = []
        for seed in TF.SEEDS:
            p = TF.T / 'results/genesis_main/readouts' / r['model'] / 'readouts_extra' / f"{r['task']}_{seed}_pca16_ordered_target" / r['variable'] / 'summary.json'
            if p.exists():
                vals.append(json.loads(p.read_text())['metrics']['r2'])
        sc.append(dict(model=r['model'], task=r['task'], edit=r['edit'], variable=r['variable'],
                       readability_r2=float(np.mean(vals)) if len(vals) == 3 else None, deletion_fraction=r['future_frac_oracle']))
    if not sc:
        return []
    with path_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sc[0]))
        w.writeheader()
        w.writerows(sc)
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
    tasks = [t for t in ('mass', 'friction', 'rotation') if any(r['task'] == t for r in sc)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.4 * len(tasks) + 0.6, 2.8), dpi=200, sharey=True, squeeze=False)
    fig.patch.set_facecolor(BG)
    for ax, t in zip(axes[0], tasks):
        ax.set_facecolor(BG)
        for r in sc:
            if r['task'] != t or r['readability_r2'] is None or r['deletion_fraction'] is None:
                continue
            ax.scatter(r['readability_r2'], r['deletion_fraction'], s=30, marker=MARK[MODELS.index(r['model'])], color=CAT[r['edit']],
                       edgecolor=BG, linewidth=0.8, zorder=3)
        ax.axhline(0, color='#c3c2b7', lw=0.6, zorder=1)
        ax.axhline(1, color='#c3c2b7', lw=0.6, ls=':', zorder=1)
        ax.set_title(f'{t} → ' + ('|angle| (c), angle (ω, irr.)' if t == 'rotation' else FNICE[MAINFUT[t]]), fontsize=8, loc='left', color=INK)
        ax.set_xlabel('readability R² of edited variable')
        ax.grid(color=GRID, lw=0.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0, 0].set_ylabel('deletion effect (fraction of oracle)')
    h1 = [Line2D([], [], marker='o', ls='', color=CAT[k], label=CLS[k]) for k in ('P', 'S', 'I')]
    h2 = [Line2D([], [], marker=MARK[i], ls='', color=MUTED, label=NICE[m]) for i, m in enumerate(MODELS)]
    fig.legend(handles=h1 + h2, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(path_fig.with_suffix('.' + ext), facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    return sc


def main():
    long = []
    for ds in ('main', 'decorrelated'):
        long += collect(ds)
    mr = mean_rows(long)
    for name, rows in (('per_seed_long_table.csv', long), ('seed_mean_table.csv', mr)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with (OUT / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    for ds in ('main', 'decorrelated'):
        grid_fig(mr, ds, 'deletion', OUT / f'fig_graded_deletion_{ds}.png')
        grid_fig(mr, ds, 'deletion', OUT / f'fig_graded_deletion_{ds}_appendix_within_group_shuffle.png', appendix=True)
        grid_fig(mr, ds, 'exchange', OUT / f'fig_graded_exchange_{ds}.png')
    sc = scatter(mr, OUT / 'scatter_decodability.csv', OUT / 'fig_scatter_decodability.png')
    L = ['Graded LEACE deletion / matched random / label-permutation / exchange on the fixed future readout.',
         'Counts are real: per (model, scene, future) 3 split seeds; per alpha 100 norm-matched random directions, 100 global',
         'label-permutation LEACE erasers (MAIN null control) and 100 within-group label-shuffle erasers (APPENDIX only);',
         'deletion alpha 0.25/0.5/0.75/1; exchange dose 0/0.25/0.5/0.75/1.  main = original Genesis; decorrelated = decorrelated supplement',
         'mass/friction.  Video / group counts per scene (from the run summaries: dev + test videos):',
         'Collinearity (original data): within-group |r(v, scene parameter)| — see per scene below; m and v (mu and v) deletion',
         'effects are NOT separable on the original data; the decorrelated supplement is the control for this.']
    for ds in ('main', 'decorrelated'):
        runs = defaultdict(list)
        for p in (OUT / ds).glob('*/*/summary.json'):
            s = json.loads(p.read_text())
            runs[(s['task'])].append(s)
        for t, ss in sorted(runs.items()):
            rr = [s['within_group_abs_r_S_vs_P'] for s in ss if s['within_group_abs_r_S_vs_P']['median'] is not None]
            tot = sorted({s['test_videos'] + s['dev_videos'] for s in ss})
            tg = sorted({s['test_groups'] for s in ss})
            L.append(f'[{ds}] {t}: {tot} videos per run (dev+test), test videos/run {sorted({s["test_videos"] for s in ss})}, '
                     f'test groups/run {tg}')
            if rr:
                L.append(f'[{ds}] {t}: within-group |r(S,P)| median {np.median([r["median"] for r in rr]):.3f} '
                         f'(min {min(r["min"] for r in rr):.3f}, max {max(r["max"] for r in rr):.3f}); '
                         f'runs {len(ss)}, test videos/run {sorted({s["test_videos"] for s in ss})}')
    L.append('')
    L.append('Deletion at alpha=1 (3-seed mean fraction of the oracle drop; random/shuffle = median; p = P(control >= LEACE damage)):')
    for ds in ('main', 'decorrelated'):
        for m in MODELS:
            for t in ('mass', 'friction', 'rotation'):
                parts = []
                for e in ('P', 'S', 'I'):
                    fut = FUT(t, e)
                    a = get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind='leace', alpha=1.0)
                    if not a:
                        continue
                    rnd = get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind='random_support', alpha=1.0)
                    shf = get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind='label_shuffle', alpha=1.0)
                    pgl = get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind='label_permute_global', alpha=1.0)
                    f = lambda v: 'NA' if v is None else f'{v:+.2f}'
                    sym = SYM.get((t, e), 'irr')
                    if fut != MAINFUT[t]:
                        sym += f" [{FNICE[fut]}, base R2 {a[0]['cell_baseline_future_r2']:.3f}" + ('' if a[0]['interpretable'] else ', UNINTERPRETABLE') + ']'
                    parts.append(f"{sym} {f(a[0]['future_frac_oracle'])} (rnd {f(rnd[0]['future_frac_oracle']) if rnd else 'NA'}, "
                                 f"perm {f(pgl[0]['future_frac_oracle']) if pgl else 'NA'}; within-grp shuf "
                                 f"{f(shf[0]['future_frac_oracle']) if shf else 'NA'})")
                if parts:
                    fut = MAINFUT[t]
                    q = get(mr, ds=ds, model=m, task=t, future=fut, edit='F', kind='leace', alpha=1.0)
                    base = q[0]['baseline_future_r2'] if q else None
                    qual = q[0]['qualified_seeds'] if q else 0
                    flag = '' if base is not None and base >= MIN_BASE else '  ** UNINTERPRETABLE (base R2 < 0.3; excluded) **'
                    L.append(f'[{ds}] {NICE[m]:13s} {t:8s} base R2 {base:.3f} (qualified seeds {qual}/3): ' + '; '.join(parts) + flag)
    L.append('')
    L.append('Interpretable cells only (base R2 >= 0.3), alpha=1, median over models of the 3-seed mean fraction of the oracle drop:')
    for ds in ('main', 'decorrelated'):
        for t in ('mass', 'friction', 'rotation'):
            for e in ('P', 'S', 'I'):
                vals = {k: [r['future_frac_oracle'] for r in get(mr, ds=ds, task=t, future=FUT(t, e), edit=e, kind=k, alpha=1.0)
                            if r['interpretable'] and r['future_frac_oracle'] is not None]
                        for k in ('leace', 'random_support', 'label_permute_global', 'label_shuffle')}
                if vals['leace']:
                    excl = [NICE[r['model']] for r in get(mr, ds=ds, task=t, future=FUT(t, e), edit=e, kind='leace', alpha=1.0)
                            if not r['interpretable']]
                    L.append(f"[{ds}] {t:8s} {SYM.get((t, e), 'irr'):3s} n_models {len(vals['leace'])}: LEACE {np.median(vals['leace']):+.2f}, "
                             f"random {np.median(vals['random_support']):+.2f}, global perm {np.median(vals['label_permute_global']):+.2f}, "
                             f"within-grp shuffle {np.median(vals['label_shuffle']):+.2f}" + (f"; excluded: {', '.join(excl)}" if excl else ''))
    for ds in ('main',):
        vals = {k: [r['future_frac_oracle'] for r in get(mr, ds=ds, task='rotation', future='future_angle', edit='P', kind=k, alpha=1.0)
                    if r['interpretable'] and r['future_frac_oracle'] is not None] for k in ('leace', 'random_support', 'label_permute_global')}
        if vals['leace']:
            L.append(f"[{ds}] rotation c   (secondary: signed future angle) n_models {len(vals['leace'])}: LEACE {np.median(vals['leace']):+.2f}, "
                     f"random {np.median(vals['random_support']):+.2f}, global perm {np.median(vals['label_permute_global']):+.2f}")
    L.append('')
    L.append('Main future readout: displacement (mass/friction); rotation: |future angle| for c, signed future angle for ω and irr.')
    L.append('')
    L.append('Why the within-group shuffle is not a null control: |cos| (whitened space) between the shuffled-label LEACE direction')
    L.append('and the true direction, median over runs (global permutation vs within-group shuffle):')
    L.append('(cos uses base groups as strata; for irr in mass/friction end_y is constant within groups, so cos=1 is trivial there and')
    L.append(' the x2 within-stratum control used mass/mu branches instead.)')
    for ds in ('main', 'decorrelated'):
        for t in ('mass', 'friction', 'rotation'):
            for e in ('P', 'S', 'I'):
                rr = [r for r in get(mr, ds=ds, task=t, future=FUT(t, e), edit=e, kind='label_permute_global', alpha=1.0)
                      if r['cos_global'] is not None]
                if rr:
                    L.append(f"[{ds}] {t:8s} {SYM.get((t, e), 'irr'):3s} global {np.median([r['cos_global'] for r in rr]):.2f}, "
                             f"within-group {np.median([r['cos_within'] for r in rr]):.2f}")
    L.append('')
    L.append('Exchange at dose 1 (fraction of the oracle exchange effect, same donors):')
    for ds in ('main', 'decorrelated'):
        for m in MODELS:
            for t in ('mass', 'friction', 'rotation'):
                parts = []
                for e in ('P', 'S', 'I'):
                    fut = FUT(t, e)
                    a = get(mr, ds=ds, model=m, task=t, future=fut, edit=e, kind='exchange', alpha=1.0)
                    if a and a[0]['future_frac_oracle'] is not None:
                        lab = SYM.get((t, e), 'irr') + (f' [{FNICE[fut]}]' if fut != MAINFUT[t] else '')
                        parts.append(f"{lab} {a[0]['future_frac_oracle']:+.2f}" + ('' if a[0]['interpretable'] else ' (UNINTERPRETABLE)'))
                if parts:
                    L.append(f'[{ds}] {NICE[m]:13s} {t:8s} ' + '; '.join(parts))
    L.append('')
    L.append('Notes: cells with 3-seed mean future baseline R^2 < 0.3 are marked UNINTERPRETABLE and excluded from conclusions and')
    L.append('the experiment-C scatter (fig_scatter_x2); the flag uses the TEST baseline as instructed.  With the validation R^2 of the')
    L.append('future head instead, the flags are identical except VGGT-1B rotation signed angle (val 0.33 vs test 0.06).')
    L.append('Decorrelated-supplement friction future head baseline R^2 is ~0; reported as is')
    L.append('decision. Within-group label shuffle is reported in the appendix figure only (see |cos| above).')
    missing = [f'{ds}/{m}' for ds in ('main', 'decorrelated') for m in MODELS if not list((OUT / ds / m).glob('*/summary.json'))]
    if missing:
        L.append('MISSING: ' + ', '.join(missing))
    (OUT / 'summary.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:12]))
    print(f'long {len(long)} rows, mean {len(mr)} rows, scatter {len(sc)} points')


if __name__ == '__main__':
    main()
