"""Tables for the deletion experiment with full-space random controls.
Reads T4/res/random_controls/{old_window_savedz, old_window_reextracted, new_window}/<m>/<cell>/summary.json and writes
T4/results/deletion_full_space_random_controls/{deletion_per_seed_long.csv, deletion_seed_mean.csv,
reproduction_check.csv, tables_raw.txt}.  Table 21 uses window=old_window_savedz, kind=random_full, alpha=1.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

T4 = Path(os.environ.get('OUTPUT_ROOT', 'outputs')) / 'paper_runs_20261108_night'
RES = T4 / 'res/random_controls'
OUT = T4 / 'results/deletion_full_space_random_controls'
SAVED_RUN = Path(os.environ.get('OUTPUT_ROOT', 'outputs')) / 'paper_runs_20261105/results/pooled_interventions/main'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
NAME = {'dinov3_vitl16': 'DINOv3-L', 'vjepa21_vitl': 'V-JEPA2.1-L', 'qwen3vl_8b_vis': 'Qwen3-VL-8B (vision)',
        'ltx25_22b': 'LTX-2.5', 'vggt_1b': 'VGGT-1B', 'cosmos25_2b': 'Cosmos2.5-2B'}
WIN = {'old_window_savedz': 'previous window (saved PCA16 coordinates)', 'old_window_reextracted': 'previous window (re-extracted features)',
       'new_window': 'new window'}
VARS = {'mass': [('m', 'P', 'future_displacement'), ('v', 'S', 'future_displacement'), ('irrelevant', 'I', 'future_displacement')],
        'friction': [('μ', 'P', 'future_displacement'), ('v', 'S', 'future_displacement'), ('irrelevant', 'I', 'future_displacement')],
        'rotation': [('c', 'P', 'future_angle_abs'), ('ω', 'S', 'future_angle'), ('irrelevant', 'I', 'future_angle')]}
SCN = {'mass': 'mass scene', 'friction': 'friction scene', 'rotation': 'rotation scene'}
KINDS = ['leace', 'random_support', 'random_full', 'random_raw']
ALPHAS = [0.25, 0.5, 0.75, 1.0]
SEEDS = [91801, 91802, 91803]
QUAL = 0.3


def load(win, m, task, seed, fut):
    p = RES / win / m / f'{task}_{seed}_{fut}' / 'summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    long = []
    for win in WIN:
        for m in MODELS:
            for task, vs in VARS.items():
                for lab, tag, fut in vs:
                    for seed in SEEDS:
                        s = load(win, m, task, seed, fut)
                        if s is None:
                            continue
                        for d in s['edits'][tag]['deletion']:
                            for k in KINDS:
                                if k == 'leace':
                                    fr, p = d['future_frac_oracle'], None
                                elif k in d:
                                    fr, p = d[k]['future_frac_oracle_median'], d[k]['leace_more_damaging_p']
                                else:
                                    continue
                                long.append(dict(window=win, model=m, scene=task, variable=lab, edit=tag, future=fut, seed=seed,
                                                 alpha=d['alpha'], kind=k, frac_of_oracle=fr, p_control_ge_leace=p,
                                                 baseline_future_r2=s['baseline_future_r2'], layer=s.get('layer_name'),
                                                 test_videos=s['test_videos'], dev_videos=s['dev_videos'],
                                                 test_groups=s['test_groups']))
    with (OUT / 'deletion_per_seed_long.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(long[0]))
        w.writeheader()
        w.writerows(long)
    agg = defaultdict(list)
    for r in long:
        agg[(r['window'], r['model'], r['scene'], r['variable'], r['alpha'], r['kind'])].append(r)
    mean_rows = []
    for (win, m, task, lab, a, k), rs in agg.items():
        fr = [r['frac_of_oracle'] for r in rs if r['frac_of_oracle'] is not None]
        base = float(np.mean([r['baseline_future_r2'] for r in rs]))
        ps = [r['p_control_ge_leace'] for r in rs if r['p_control_ge_leace'] is not None]
        mean_rows.append(dict(window=win, model=m, scene=task, variable=lab, alpha=a, kind=k, n_seeds=len(rs),
                              frac_of_oracle_mean=float(np.mean(fr)) if fr else None,
                              p_control_ge_leace_max=max(ps) if ps else None, baseline_future_r2_mean=base,
                              interpretable=bool(base >= QUAL)))
    mean_rows.sort(key=lambda r: (list(WIN).index(r['window']), MODELS.index(r['model']), list(VARS).index(r['scene']),
                                  [v[0] for v in VARS[r['scene']]].index(r['variable']), r['alpha'], KINDS.index(r['kind'])))
    with (OUT / 'deletion_seed_mean.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mean_rows[0]))
        w.writeheader()
        w.writerows(mean_rows)
    M = {(r['window'], r['model'], r['scene'], r['variable'], r['alpha'], r['kind']): r for r in mean_rows}
    rep = []
    for win in ('old_window_savedz', 'old_window_reextracted'):
        for m in MODELS:
            for cell in sorted((RES / win / m).glob('*/summary.json')):
                new = json.loads(cell.read_text())
                old = json.loads((SAVED_RUN / m / cell.parent.name / 'summary.json').read_text())
                dl = ds = 0.0
                for tag in 'PSIF':
                    for a_n, a_o in zip(new['edits'][tag]['deletion'], old['edits'][tag]['deletion']):
                        if None not in (a_n['future_frac_oracle'], a_o['future_frac_oracle']):
                            dl = max(dl, abs(a_n['future_frac_oracle'] - a_o['future_frac_oracle']))
                        rn = a_n.get('random_support', {}).get('future_frac_oracle_median')
                        ro = a_o.get('random_support', {}).get('future_frac_oracle_median')
                        if None not in (rn, ro):
                            ds = max(ds, abs(rn - ro))
                rep.append(dict(window=win, model=m, cell=cell.parent.name, max_abs_diff_leace=dl,
                                max_abs_diff_random_support=ds,
                                abs_diff_baseline_r2=abs(new['baseline_future_r2'] - old['baseline_future_r2']),
                                z_diff_over_sd=new.get('z_max_abs_diff_vs_saved_over_sd')))
    with (OUT / 'reproduction_check.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rep[0]))
        w.writeheader()
        w.writerows(rep)
    lines = []
    for win in rep and {r['window'] for r in rep}:
        rr = [r for r in rep if r['window'] == win]
        lines.append(f'[reproduction] {WIN[win]}: {len(rr)} cells (model x scene x seed x future readout); max diff of LEACE deletion effect '
                     f'{max(r["max_abs_diff_leace"] for r in rr):.2e}, max diff of support-random control '
                     f'{max(r["max_abs_diff_random_support"] for r in rr):.2e}, max diff of baseline R2 {max(r["abs_diff_baseline_r2"] for r in rr):.2e}')
        zs = [r['z_diff_over_sd'] for r in rr if r['z_diff_over_sd'] is not None]
        if zs:
            lines.append(f'       max diff / sd of PCA16 coordinates from re-extracted features vs saved values = {max(zs):.2e}')
    lines.append('')

    def cell(win, m, task, lab, a, k):
        r = M.get((win, m, task, lab, a, k))
        return None if r is None or r['frac_of_oracle_mean'] is None else r['frac_of_oracle_mean']

    for win in ('new_window', 'old_window_reextracted', 'old_window_savedz'):
        lines.append(f'==== {WIN[win]}: future-readout drop at deletion strength 1 as a fraction of the oracle drop (mean of 3 split seeds; random controls = median of 100 draws per seed)')
        lines.append('     columns: LEACE | support random | full-space random (PCA16 coordinates) | raw full-dimensional feature-space random; baseline = future-readout test R2 (3-seed mean)')
        for m in MODELS:
            for task, vs in VARS.items():
                parts = []
                base = None
                for lab, tag, fut in vs:
                    r = M.get((win, m, task, lab, 1.0, 'leace'))
                    if r is None:
                        continue
                    base = r['baseline_future_r2_mean']
                    vals = [cell(win, m, task, lab, 1.0, k) for k in KINDS]
                    flag = '' if r['interpretable'] else '(uninterpretable)'
                    parts.append(f'{lab}{flag} ' + ' | '.join('—' if v is None else f'{v:+.2f}' for v in vals))
                if parts:
                    lines.append(f'  {NAME[m]:<16} {SCN[task]} baseline R2 {base:.2f}:  ' + ';  '.join(parts))
        lines.append('')
        lines.append(f'  {WIN[win]}: model medians over interpretable cells (baseline R2 >= 0.3), deletion strength 0.25/0.5/0.75/1:')
        for task, vs in VARS.items():
            for lab, tag, fut in vs:
                ms = [m for m in MODELS if (win, m, task, lab, 1.0, 'leace') in M and M[(win, m, task, lab, 1.0, 'leace')]['interpretable']]
                excl = [NAME[m] for m in MODELS if (win, m, task, lab, 1.0, 'leace') in M and m not in ms]
                if not ms:
                    continue
                seg = []
                for k in KINDS:
                    v = []
                    for a in ALPHAS:
                        xs = [cell(win, m, task, lab, a, k) for m in ms]
                        xs = [x for x in xs if x is not None]
                        v.append(f'{np.median(xs):+.2f}' if xs else '—')
                    seg.append({'leace': 'LEACE', 'random_support': 'support random', 'random_full': 'full-space random',
                                'random_raw': 'raw-space random'}[k] + ' ' + '/'.join(v))
                lines.append(f'    {SCN[task]} {lab:<3} n_models {len(ms)}: ' + '; '.join(seg) + (f' (excluded: {", ".join(excl)})' if excl else ''))
        lines.append('')
    fig(M)
    (OUT / 'tables_raw.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:12]))



def fig(M):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': '#52514e', 'axes.linewidth': 0.6, 'xtick.color': '#52514e',
                         'ytick.color': '#52514e', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    sty = {'leace': ('#2a78d6', 'o', '-', 'LEACE deletion'), 'random_support': ('#eb6834', 's', '-', 'Random, support subspace'),
           'random_full': ('#1baf7a', '^', '--', 'Random, full PCA16 space'),
           'random_raw': ('#eda100', 'D', ':', 'Random, raw full-dim feature space')}
    sname = {'mass': 'Mass batch', 'friction': 'Friction batch', 'rotation': 'Rotation batch'}
    vname = {'m': 'mass m', 'v': 'speed v', 'irrelevant': 'irrelevant', 'μ': 'friction μ', 'c': 'damping c', 'ω': 'ang. velocity ω'}
    for win in ('new_window', 'old_window_reextracted'):
        f, axes = plt.subplots(3, 3, figsize=(7.0, 6.0), sharex=True, sharey=True)
        for r_, (task, vs) in enumerate(VARS.items()):
            for c_, (lab, tag, fut) in enumerate(vs):
                ax = axes[r_, c_]
                ms = [m for m in MODELS if (win, m, task, lab, 1.0, 'leace') in M and M[(win, m, task, lab, 1.0, 'leace')]['interpretable']]
                for k in KINDS:
                    ys = []
                    for a in ALPHAS:
                        xs = [M[(win, m, task, lab, a, k)]['frac_of_oracle_mean'] for m in ms if (win, m, task, lab, a, k) in M]
                        ys.append(np.median(xs) if xs else np.nan)
                    col, mk, ls, name = sty[k]
                    ax.plot(ALPHAS, ys, color=col, marker=mk, ls=ls, lw=1.8, ms=4.5, label=name)
                ax.axhline(0, color='#c3c2b7', lw=0.6)
                ax.set_title(f'{sname[task]}: {vname[lab]}  (n={len(ms)} models)', fontsize=7)
                ax.grid(axis='y', color='#e4e3df', lw=0.5)
                if r_ == 2:
                    ax.set_xlabel('Deletion strength')
                if c_ == 0:
                    ax.set_ylabel('Future-readout drop / oracle drop')
        h, l = axes[0, 0].get_legend_handles_labels()
        f.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=7)
        f.suptitle('Graded LEACE deletion vs norm-matched random directions (median over interpretable models, 3 seeds, 100 draws)',
                   fontsize=7.5)
        f.tight_layout(rect=(0, 0.04, 1, 0.97))
        for ext in ('png', 'pdf'):
            f.savefig(OUT / f'fig_deletion_dose_{"new_window" if win == "new_window" else "old_window"}.{ext}', dpi=220)
        plt.close(f)


if __name__ == '__main__':
    main()
