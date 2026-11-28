"""tables + figures for the Genesis friction layer-wise readouts (main 6 models) and addition A (scale).
Reads only results/genesis_friction/<model>/{layerwise_<model>.json, anchor_check.json} (+ previous-round csv); no features.
Outputs (T2/results/genesis_friction/):
  layerwise_friction.csv          model,task,target,layer,idx,rel_depth,readout,seed,val_r2,test_r2[,alpha|wd,epochs]
  single_cell.csv / summary.txt   best layer (val-selected) numbers next to the previous round and the user's draft
  fig_layerwise_friction.{pdf,png}
  scale/scale_table.{csv,md}, scale/fig_scale_speed.{pdf,png}
"""
from __future__ import annotations
import os

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / 'paper_runs_20261105'
RES = Path(os.environ.get("OUTPUT_ROOT", "")) / 'paper_runs_20261106_layerwise/results/genesis_friction'
MAIN = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
NAME = {'dinov3_vitl16': 'DINOv3-L', 'vjepa21_vitl': 'V-JEPA 2.1-L', 'qwen3vl_8b_vis': 'Qwen3-VL-8B vis', 'ltx25_22b': 'LTX-2.5',
        'vggt_1b': 'VGGT-1B', 'cosmos25_2b': 'Cosmos-P2.5-2B post',
        'dinov3_vits16': 'DINOv3-S', 'dinov3_vitb16': 'DINOv3-B', 'dinov3_vith16plus': 'DINOv3-H+', 'dinov3_vit7b16': 'DINOv3-7B',
        'vjepa21_vitb': 'V-JEPA 2.1-B', 'vjepa21_vitg': 'V-JEPA 2.1-g', 'vjepa21_vitG': 'V-JEPA 2.1-G'}
TGT = {'speed_mean': 'mean speed', 'friction': 'friction mu'}
TARGETS = ['speed_mean', 'friction']
DRAFT = {'dinov3_vitl16': {'speed_mean': (None, None), 'friction': (0.921, 0.916)},
         'vjepa21_vitl': {'speed_mean': (0.993, 0.933), 'friction': (0.977, 0.920)},
         'qwen3vl_8b_vis': {'speed_mean': (0.990, 0.970), 'friction': (0.950, 0.945)},
         'ltx25_22b': {'speed_mean': (1.000, None), 'friction': (0.998, None)},
         'vggt_1b': {'speed_mean': (0.995, None), 'friction': (0.937, None)},
         'cosmos25_2b': {'speed_mean': (1.000, None), 'friction': (0.996, None)}}
SCALE = [('dinov3_vits16', 'DINOv3', 21.6), ('dinov3_vitb16', 'DINOv3', 85.7), ('dinov3_vitl16', 'DINOv3', 303.1),
         ('dinov3_vith16plus', 'DINOv3', 840.6), ('dinov3_vit7b16', 'DINOv3', 6716.0),
         ('vjepa21_vitb', 'V-JEPA 2.1', 86), ('vjepa21_vitl', 'V-JEPA 2.1', 304), ('vjepa21_vitg', 'V-JEPA 2.1', 1012),
         ('vjepa21_vitG', 'V-JEPA 2.1', 1843)]
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']


def prev_e0(model, target):
    """previous-round genesis_rerun E0 ridge (all sigma x layers for LTX/Cosmos), 3-seed mean."""
    p = T / f'results/genesis_rerun/anchor/per_label_{model}.csv'
    if not p.exists():
        return None
    for r in csv.DictReader(open(p)):
        if r['task'] == 'friction' and r['target'] == target:
            return float(r['mean3'])
    return None


def load(model):
    p = RES / model / f'layerwise_{model}.json'
    a = RES / model / 'anchor_check.json'
    return (json.loads(p.read_text()) if p.exists() else None), (json.loads(a.read_text()) if a.exists() else None)


def f(v, n=4):
    return '—' if v is None else f'{v:.{n}f}'


def layer_csv(models):
    rows = []
    for m in models:
        J, _ = load(m)
        if J is None:
            continue
        for t in TARGETS:
            for e in J['per_layer'][t]:
                for rd in ('mlp', 'ridge', 'mlp_fixed'):
                    for s in [*map(str, J['seeds']), 'mean3']:
                        if s == 'mean3':
                            v, te, extra = e[rd]['mean3_val_r2'], e[rd]['mean3_test_r2'], ''
                        else:
                            d = e[rd][s]
                            v, te = d['val_r2'], d['test_r2']
                            extra = (f"alpha={d['alpha']}" if rd == 'ridge' else f"wd={d['wd']};epochs={d['epochs']}" if rd == 'mlp' else 'wd=0.01;epochs=400')
                        rows.append(dict(model=m, task='genesis_friction', target=t, layer=e['layer'], idx=e['idx'], axis=e['axis'],
                                         rel_depth=round(e['rel_depth'], 4), readout=rd, metric='r2', seed=s, val=v, test=te, hparams=extra))
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def single_cell():
    out, lines = [], []
    for m in MAIN:
        J, A = load(m)
        for t in TARGETS:
            r = dict(model=NAME[m], target=TGT[t])
            if J is None:
                r['status'] = 'MISSING'
                out.append(r)
                continue
            for rd in ('ridge', 'mlp'):
                s = J['selected'][t][rd]
                r[f'{rd}_best_layer'] = s['common_layer']
                r[f'{rd}_rel_depth_pct'] = round(100 * s['common_rel_depth'], 1)
                r[f'{rd}_test'] = s['common_test_r2']
                r[f'{rd}_val'] = s['common_val_r2']
                r[f'{rd}_perseed_sel_test'] = s['per_seed_mean3_test_r2']
                r[f'{rd}_perseed_layers'] = '/'.join(map(str, s['per_seed_layers']))
            r['mlp_fixed_perseed_sel_test'] = J['selected'][t]['mlp_fixed']['per_seed_mean3_test_r2']
            r['prev_ridge_genesis_rerun_E0'] = prev_e0(m, t)
            if A:
                r['prev_ridge_anchor_layers'] = A[f'mean3_{t}']['ridge_old']
                r['prev_mlp128'] = A[f'mean3_{t}']['mlp_old']
                r['anchor_ok'] = A.get('anchor_ok')
            r['draft_ridge'], r['draft_mlp'] = DRAFT[m][t]
            r['n_blocks'] = J['n_blocks']
            r['sigma'] = J['sigma']
            out.append(r)
    return out


def fig_layers(models):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                         'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for ci, m in enumerate(models):
        J, _ = load(m)
        if J is None:
            continue
        for i, t in enumerate(TARGETS):
            for j, rd in enumerate(('mlp', 'ridge')):
                pl = J['per_layer'][t]
                x = [100 * e['rel_depth'] for e in pl]
                y = [e[rd]['mean3_test_r2'] for e in pl]
                a = ax[i, j]
                a.plot(x, y, color=COLORS[ci], lw=2, marker='o', ms=3, label=NAME[m])
                b = J['selected'][t][rd]
                a.plot([100 * b['common_rel_depth']], [b['common_test_r2']], marker='*', ms=11, color=COLORS[ci],
                       markeredgecolor='#fcfcfb', markeredgewidth=1.0, zorder=5)
    for i, t in enumerate(TARGETS):
        for j, rd in enumerate(('MLP (main)', 'ridge')):
            a = ax[i, j]
            a.set_title(f'{TGT[TARGETS[i]]} - {rd}', fontsize=10, loc='left', color='#0b0b0b')
            a.grid(axis='y', color='#e4e3df', lw=0.6)
            a.set_ylim(max(0.0, a.get_ylim()[0]), 1.005)
            if j == 0:
                a.set_ylabel('test R$^2$ (3-split mean)')
            if i == 1:
                a.set_xlabel('relative depth (block / #blocks, %)')
    ax[0, 0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Genesis friction batch (128 videos, 3 splits): per-block readout; star = layer picked on validation', fontsize=10)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(RES / f'fig_layerwise_friction.{ext}', dpi=200)
    plt.close(fig)


def scale():
    rows = []
    for m, fam, p in SCALE:
        J, A = load(m)
        r = dict(model=NAME[m], family=fam, params_M=p)
        if J is None:
            r['status'] = 'MISSING'
            rows.append(r)
            continue
        t = 'speed_mean'
        for rd in ('ridge', 'mlp'):
            s = J['selected'][t][rd]
            r[f'{rd}_best_layer'] = f"{s['common_layer']}/{J['n_blocks']}"
            r[f'{rd}_rel_depth_pct'] = round(100 * s['common_rel_depth'], 1)
            r[f'{rd}_test_r2'] = round(s['common_test_r2'], 4)
            r[f'{rd}_perseed_sel_test_r2'] = round(s['per_seed_mean3_test_r2'], 4)
        if A:
            r['prev_ridge'] = A['mean3_speed_mean']['ridge_old']
            r['prev_mlp128'] = A['mean3_speed_mean']['mlp_old']
            r['anchor_ok'] = A.get('anchor_ok')
        rows.append(r)
    d = RES / 'scale'
    d.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[[k in r for r in rows].index(True)]).index(k))
    for r in rows:
        for k in keys:
            r.setdefault(k, None)
    write_csv(d / 'scale_table.csv', rows)
    cols = ['model', 'params_M', 'ridge_best_layer', 'ridge_test_r2', 'mlp_best_layer', 'mlp_test_r2', 'ridge_perseed_sel_test_r2',
            'mlp_perseed_sel_test_r2', 'prev_ridge', 'prev_mlp128']
    md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        md.append('| ' + ' | '.join('—' if r.get(c) is None else (f'{r[c]:.4f}' if isinstance(r[c], float) and c != 'params_M' else str(r[c])) for c in cols) + ' |')
    (d / 'scale_table.md').write_text('Genesis friction batch, target = mean speed (speed_mean); test R^2, 3-split mean; '
                                      'best layer = one layer per model picked on the 3-split mean validation R^2.\n\n' + '\n'.join(md) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for j, rd in enumerate(('mlp', 'ridge')):
        a = ax[j]
        for ci, fam in enumerate(('DINOv3', 'V-JEPA 2.1')):
            rr = [r for r in rows if r['family'] == fam and r.get(f'{rd}_test_r2') is not None]
            a.plot([r['params_M'] for r in rr], [r[f'{rd}_test_r2'] for r in rr], color=COLORS[ci], lw=2, marker='o', ms=6, label=fam)
            for r in rr:
                a.annotate(r['model'].split('-')[-1], (r['params_M'], r[f'{rd}_test_r2']), textcoords='offset points',
                           xytext=(0, 6), ha='center', fontsize=7, color='#52514e')
        a.set_xscale('log')
        a.set_xlabel('parameters (M, log)')
        a.set_title(('MLP (main)' if rd == 'mlp' else 'ridge') + ' - mean speed', loc='left', fontsize=10)
        a.grid(axis='y', color='#e4e3df', lw=0.6)
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
    ax[0].set_ylabel('test R$^2$ (3-split mean, val-selected layer)')
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(d / f'fig_scale_speed.{ext}', dpi=200)
    plt.close(fig)
    return rows


def main():
    allm = MAIN + [m for m, _, _ in SCALE if m not in MAIN]
    rows = layer_csv(allm)
    if rows:
        write_csv(RES / 'layerwise_friction.csv', rows)
    sc = single_cell()
    keys = []
    for r in sc:
        keys += [k for k in r if k not in keys]
    for r in sc:
        for k in keys:
            r.setdefault(k, None)
    write_csv(RES / 'single_cell.csv', sc)
    fig_layers(MAIN)
    srows = scale()
    L = ['Genesis friction batch: mean speed (speed_mean) and friction coefficient mu (column mu / target friction)',
         '128 videos (32 groups), 3 fixed splits 91801/2/3 (train/val/test 64/32/32 videos, 16/8/8 groups); test R^2, 3-split mean.',
         'best layer = ONE layer per model x target x readout, picked by the 3-split mean VALIDATION R^2 (test never used);',
         '"per-seed" = previous-round rule (each split picks its own layer on val). MLP = val-selected wd/epochs (main);',
         'MLP fixed = original 400-epoch config. LTX/Cosmos at sigma* = t671. Layer = 1-based block (VGGT 0 = enc).', '']
    hdr = f"{'model':<20}{'target':<12}{'ridge L(%)':>12}{'ridge':>8}{'MLP L(%)':>12}{'MLP':>8}{'ridge/seed':>11}{'MLP/seed':>9}{'MLPfix/seed':>12}{'prevE0 ridge':>13}{'prev MLP128':>12}{'draft R/M':>14}"
    L += [hdr, '-' * len(hdr)]
    for r in sc:
        if r.get('status') == 'MISSING':
            L.append(f"{r['model']:<20}{r['target']:<12}  MISSING")
            continue
        L.append(f"{r['model']:<20}{r['target']:<12}{str(r['ridge_best_layer']) + '(' + str(r['ridge_rel_depth_pct']) + ')':>12}{f(r['ridge_test'], 3):>8}"
                 f"{str(r['mlp_best_layer']) + '(' + str(r['mlp_rel_depth_pct']) + ')':>12}{f(r['mlp_test'], 3):>8}{f(r['ridge_perseed_sel_test'], 3):>11}"
                 f"{f(r['mlp_perseed_sel_test'], 3):>9}{f(r['mlp_fixed_perseed_sel_test'], 3):>12}{f(r['prev_ridge_genesis_rerun_E0'], 3):>13}{f(r.get('prev_mlp128'), 3):>12}"
                 f"{f(r['draft_ridge'], 3) + '/' + f(r['draft_mlp'], 3):>14}")
    L += ['', 'Anchors (previous-round candidate layers; ridge per-seed |diff| <= 0.01, MLP fixed 3-split mean |diff| <= 0.02):']
    for m in allm:
        _, A = load(m)
        if A:
            rv = ' (MLP rule failed; hand review OK: ' + m + '/ANCHOR_REVIEW.txt)' if (RES / m / 'ANCHOR_REVIEW.txt').exists() else ''
            L.append(f"  {NAME[m]:<20} ok={A.get('anchor_ok')}{rv} ridge max|d|={f(A.get('ridge_max_abs_diff'), 5)} MLPfix mean3 max|d|={f(A.get('mlp_fixed_mean3_max_abs_diff'), 4)}  "
                     + '  '.join(f"{t}: ridge {f(A[f'mean3_{t}']['ridge_new'])} vs {f(A[f'mean3_{t}']['ridge_old'])}, MLPfix {f(A[f'mean3_{t}']['mlp_fixed_new'])} vs {f(A[f'mean3_{t}']['mlp_old'])}" for t in TARGETS))
        else:
            L.append(f'  {NAME[m]:<20} anchor MISSING')
    L += ['', 'Scale (addition A), mean speed: see scale/scale_table.md']
    for r in srows:
        L.append(f"  {r['model']:<16}{r['params_M']:>8}M  ridge {r.get('ridge_best_layer')} {f(r.get('ridge_test_r2'), 4)}  MLP {r.get('mlp_best_layer')} {f(r.get('mlp_test_r2'), 4)}")
    (RES / 'summary.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
