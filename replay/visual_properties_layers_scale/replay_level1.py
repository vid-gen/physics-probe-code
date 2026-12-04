"""Level-1 replay for the visual object-property, readout, layer and model-size results.

Recomputes every owned number of Tables 2, 10, 19 and Figures 2, 4, 11 from the released
per-sample prediction files (and, where no per-sample file exists for a layer, from the
released per-layer result file). The LTX-2.5 material panels use the full-PACO run.

Usage:  python replay_level1.py [--release-root <path to the release folder>]
Writes replay_cells.csv (one row per value) and replay_errors.csv (summary) next to this file.
Only numpy, pandas and scipy are needed; no GPU and no features.
"""
import argparse, json, os, csv
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--release-root', default=os.path.abspath(os.path.join(HERE, '..', '..')))
args = ap.parse_args()
ROOT = args.release_root


def bacc(d):
    y = d['label'].values.astype(int); p = d['pred'].values.astype(int)
    return 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())


def mat(d, which, nfold):
    if which == 'seen': return bacc(d[d.split_name == 'S1']), int((d.split_name == 'S1').sum())
    if which == 'samecat': return bacc(d[d.split_name == 'S3']), int((d.split_name == 'S3').sum())
    vals, n = [], 0
    for f in range(nfold):
        g = d[(d.split_name == 'S2_f%d' % f) & (d.test_kind == 'unseen_unseen')]
        if len(g): vals.append(bacc(g)); n += len(g)
    return float(np.mean(vals)), n


def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def evaluate(e):
    f = os.path.join(ROOT, e['file'])
    m = e['metric']
    if m in ('mass_mae', 'mass_const'):
        d = pd.read_parquet(f); d = d[d.protocol == e['protocol']]
        col = 'const_pred_log2' if 'const_pred_log2' in d else 'const_pred'
        v = (d[col] - d.gt_log2).abs().mean() if m == 'mass_const' else (d.pred_log2 - d.gt_log2).abs().mean()
        return float(v), len(d)
    if m == 'mass_mae_selected_config':
        d = pd.read_parquet(f)
        sf = pd.read_csv(os.path.join(os.path.dirname(f), 'selected_per_fold.csv'))
        sf = sf[(sf.condition == 'random_split') & (sf['head'] == 'mlp')].iloc[0]
        wd = float(sf.wd); var = 'mlp_h%d_p%.1f_wd%s' % (int(sf.h), float(sf.p), ('%g' % wd) if wd < 0.001 else str(wd))
        d = d[(d.variant == var) & (d.protocol == 'in_domain_test') & (d.condition == 'random_split')]
        return float((d.pred_log2 - d.gt_log2).abs().mean()), len(d)
    if m == 'mat_bacc':
        d = pd.read_parquet(f); d = d[d.readout == e['readout']]
        if 'key' in d and e.get('key'): d = d[d.key == e['key']]
        return mat(d, e['which'], e['nfold'])
    if m == 'mat_mlp_seen':
        d = pd.read_parquet(f)
        return bacc(d[d.split_name == 'S1']), len(d)
    if m == 'csv_select':
        d = pd.read_csv(f)
        for k, v in e['filters'].items(): d = d[d[k].astype(str) == str(v)]
        selected = d.iloc[0]
        n = int(selected[e['count_column']]) if 'count_column' in e else 0
        return float(selected[e['column']]), n
    if m == 'genesis_ridge_json':
        j = json.load(open(f)); return float(j['per_layer'][e['target']][-1]['ridge']['mean3_test_r2']), 0
    if m == 'genesis_mlp_npz':
        vs, n = [], 0
        for s in ('91801', '91802', '91803'):
            z = np.load(f.replace('<seed>', s)); te = z['split'] == 'test'
            vs.append(r2(z['truth'][te], z['prediction'][-1][te])); n += int(te.sum())
        return float(np.mean(vs)), n
    raise ValueError(m)


spec = json.load(open(os.path.join(HERE, 'replay_spec.json')))
rows = []
for e in spec:
    v, n = evaluate(e)
    dec = None
    if e['paper'] is not None:
        s = repr(e['paper']); dec = len(s.split('.')[1]) if '.' in s else 0
    ok_paper = (e['paper'] is None) or abs(round(v, dec) - e['paper']) < 1e-9
    if e['item'] == 'Figure 2 (LTX-2.5 material, release figure)':
        ok_paper = None
    rows.append(dict(item=e['item'], row=e['row'], col=e['col'], n_samples=n, paper=e['paper'], original_recomputed=e['orig'], replay=v,
                     abs_err_vs_original=abs(v - e['orig']), matches_paper_at_printed_precision=ok_paper))

T = {}
for r in rows:
    if r['item'] == 'Table 2':
        T.setdefault(r['row'], {})[r['col']] = r['replay']
FULL = {'VideoPrism Large': (0.778, 0.648), 'VideoMAEv2 ViT-g': (0.697, 0.624), 'MiniMax-H3 (video)': (0.641, 0.613), 'LTX-2.5': (0.533, 0.522)}
LTX_MASS = (1.213, 1.942)
names = [n for n in T if n != 'Constant / chance baseline'] + ['LTX-2.5']
def sc(n, c):
    t = T.get(n, {})
    if c == 'mr': return round(t['Mass random split (log2 MAE)'], 3) if 'Mass random split (log2 MAE)' in t else LTX_MASS[0]
    if c == 'mc': return round(t['Mass category held-out (log2 MAE)'], 3) if 'Mass category held-out (log2 MAE)' in t else LTX_MASS[1]
    if c == 'ts': return round(t['Material seen (balanced acc.)'], 3) if 'Material seen (balanced acc.)' in t else FULL[n][0]
    if c == 'th': return round(t['Material held-out (balanced acc.)'], 3) if 'Material held-out (balanced acc.)' in t else FULL[n][1]
ranks = np.mean([rankdata([sc(n, 'mr') for n in names]), rankdata([sc(n, 'mc') for n in names]),
                 rankdata([-sc(n, 'ts') for n in names]), rankdata([-sc(n, 'th') for n in names])], axis=0)
final = rankdata(ranks, method='min')
derived = []
for i, n in enumerate(names):
    mret = (3.444 - sc(n, 'mc')) / (3.419 - sc(n, 'mr')); tret = (sc(n, 'th') - 0.5) / (sc(n, 'ts') - 0.5)
    derived.append(dict(model=n, rank=int(final[i]), mean_rank=ranks[i], mass_retained=round(mret, 2), material_retained=round(tret, 2)))
PRINTED = {'DINOv3 ViT-L/16': (1, .81, .55), 'SAM3': (2, .77, .57), 'Qwen3-VL-8B (visual)': (3, .79, .41), 'SigLIP 2 Base (512)': (4, .85, .42), 'VGGT-1B': (5, .70, .63),
           'VideoPrism Large': (6, .75, .53), 'V-JEPA 2.1 ViT-L': (7, .72, .54), 'MoGe-2 ViT-L': (7, .74, .55), 'FLUX.1-schnell': (9, .71, .73), 'VideoMAEv2 ViT-g': (10, .71, .63),
           'Cosmos-Predict2.5-2B': (11, .66, .69), 'MiniMax-H3 (video)': (12, .66, .80), 'MAE ViT-L/16': (13, .68, .45), 'LTX-2.5': (14, .68, .67),
           'Video Depth Anything-B': (15, .61, .46), 'WoW-1-Wan-1.3B': (16, .62, .51)}
nd = sum(1 for d in derived if (d['rank'], d['mass_retained'], d['material_retained']) != PRINTED[d['model']])

final_block_scores = {}
for r in rows:
    if r['item'] == 'Table 19' or r['item'].startswith('Figure 2 (LTX'): final_block_scores.setdefault(r['row'], {})[r['col']] = r['replay']
corr = {}
for panel, a, b in [('mass', 'Mass Ridge', 'Mass MLP'), ('material', 'Material LDA', 'Material MLP'), ('mean speed', 'Mean speed Ridge', 'Mean speed MLP'), ('friction', 'Friction Ridge', 'Friction MLP')]:
    pairs = [(scores[a], scores[b]) for scores in final_block_scores.values() if a in scores and b in scores]
    if panel != 'material':
        pairs = [(round(x, 4), round(y, 4)) for x, y in pairs]
    xs, ys = zip(*pairs)
    corr[panel] = (pearsonr(xs, ys)[0], spearmanr(xs, ys)[0], len(xs))

with open(os.path.join(HERE, 'replay_cells.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = []
def group(name, sel, note):
    g = [r for r in rows if sel(r)]
    if not g: return
    summ.append(dict(item=name, level=1, n_samples=sum(r['n_samples'] for r in g), max_abs_err=max(r['abs_err_vs_original'] for r in g),
                     metric_paper='%d printed values' % sum(1 for r in g if r['paper'] is not None), metric_replay='%d recomputed values' % len(g),
                     status='pass' if all(r['matches_paper_at_printed_precision'] for r in g if r['paper'] is not None) and max(r['abs_err_vs_original'] for r in g) < 1e-9 else 'check', note=note))
group('Table 2 (mass ridge, material LDA, constant baseline)', lambda r: r['item'] == 'Table 2', 'per-image / per-pair predictions; LTX-2.5 mass and four PACO material rows are in the full-PACO supplement')
group('Table 10 (ABO material pairs, LDA)', lambda r: r['item'] == 'Table 10', 'per-pair predictions')
group('Table 19 (final-block linear and MLP readouts)', lambda r: r['item'] == 'Table 19', 'final-block ridge for Genesis and some LDA cells from per-layer result files')
group('Figure 2 LTX-2.5 mass and material points', lambda r: r['item'].startswith('Figure 2 (LTX'),
      'ABO random-split mass and full-PACO S1 material readouts at block 48')
group('Figures 4 and 11 (model size, final block)', lambda r: r['item'] == 'Figure 4/11', 'compared with the values recomputed from the original run files; printed numbers do not exist (plotted points)')
summ.append(dict(item='Table 2 derived (Rank, Retained)', level=1, n_samples=0, max_abs_err=0.0, metric_paper='16 ranks + 32 retained values (rows owned by the full-PACO supplement enter with their printed scores)', metric_replay='%d rows differ' % nd,
                 status='pass' if nd == 0 else 'check', note='computed from the displayed 3-decimal scores'))
PR = {'mass': (0.996, 0.94), 'material': (0.894, 0.94), 'mean speed': (0.833, 0.84), 'friction': (0.879, 0.94)}
for k, (r_, rho, n) in corr.items():
    ok = abs(r_ - PR[k][0]) <= 0.0005 + 1e-9 and abs(round(rho, 2) - PR[k][1]) < 1e-9
    material = k == 'material'
    summ.append(dict(item='Figure 2 correlation (%s)' % k, level=1, n_samples=n, max_abs_err=abs(r_ - PR[k][0]),
                     metric_paper='' if material else 'r=%.3f rho=%.2f' % PR[k],
                     metric_replay='r=%.5f rho=%.5f' % (r_, rho), status='pass' if ok else 'check',
                     note=('Release figure: Pearson and Spearman correlations of six full-precision score pairs, '
                           'displayed as r=0.894, rho=0.94') if material else
                          'Pearson/Spearman over the plotted values rounded to 4 decimals; ties averaged'))

import glob
la = pd.read_csv(os.path.join(ROOT, 'predictions/visual_properties_layers_scale/layerwise/layerwise_all.csv'))
errs, n = [], 0
layer_models = ('cosmos25_2b', 'dinov3_vitl16', 'ltx25_22b', 'qwen3vl_8b_vis', 'vggt_1b', 'vjepa21_vitl')
for m in layer_models:
    d = os.path.join(ROOT, "predictions/visual_properties_layers_scale/layerwise", m, "abo_mass_ridge_all_layers")
    for f in sorted(glob.glob(d + '/*.parquet')):
        k = os.path.basename(f)[:-8]; x = pd.read_parquet(f); x = x[x.protocol == 'in_domain_test']
        v = (x.pred_log2 - x.gt_log2).abs().mean()
        ref = la[(la.model == m) & (la.task == 'abo_mass') & (la.readout == 'ridge') & (la.set == 'test') & (la.protocol == 'random') & (la.key == k)].value
        errs.append(abs(v - float(ref.iloc[0]))); n += len(x)
summ.append(dict(item='Figure 3 mass curves (ridge, every layer, 6 models)', level=1, n_samples=n, max_abs_err=max(errs), metric_paper='%d plotted points' % len(errs),
                 metric_replay='%d recomputed values' % len(errs), status='pass' if max(errs) < 1e-9 else 'check',
                 note='ABO mass predictions by layer compared with the per-layer mass scores'))

# Compare the release curve with the 48 full-PACO seen-material LDA results.
full_paco = pd.read_csv(os.path.join(ROOT, 'paco_material_abo_mass', 'predictions', 'ltx25',
                                     'paco_layerwise', 'metrics_R3_allkeys.csv'))
lda = full_paco[(full_paco.model == 'ltx25_22b') & (full_paco.split_name == 'S1') &
                (full_paco['group'] == 'all') & (full_paco.readout == 'R3')].copy()
lda['layer'] = lda.key.str.extract(r'^L(\d+)_s0\.420$', expand=False)
lda = lda.dropna(subset=['layer'])
lda['layer'] = lda.layer.astype(int)
plot_file = os.path.join(HERE, '..', '..', 'code', 'visual_properties_layers_scale',
                         'figures', 'figure3_data.csv')
plot = pd.read_csv(plot_file)
curve = plot[(plot.panel == 'material') & (plot.model == 'LTX-2.5') & (plot.readout == 'LDA')]
expected_layers = list(range(1, 49))
if sorted(lda.layer) != expected_layers or sorted(curve.layer) != expected_layers:
    raise ValueError('Figure 3(b) requires one LDA score per LTX-2.5 block (1 through 48).')
if not lda.n_pairs.eq(13893).all():
    raise ValueError('Full-PACO S1 requires 13,893 test pairs at each layer.')
compared = curve.merge(lda[['layer', 'bacc']], on='layer', validate='one_to_one')
max_err = float((compared.value - compared.bacc).abs().max())
summ.append(dict(item='Figure 3(b) LTX-2.5 material curve (release figure)', level=1,
                 n_samples=13893, max_abs_err=max_err, metric_paper='',
                 metric_replay='48 recomputed values', status='pass' if max_err < 1e-9 else 'check',
                 note='Full-PACO S1 test pairs, with one LDA balanced accuracy per block.'))

summ.append(dict(item='Level 2 (re-predict from saved features)', level=2, n_samples=0, max_abs_err='', metric_paper='', metric_replay='',
                 status='not possible', note='intermediate features were deleted after the runs; see DELETED_MATERIALS_AND_REBUILD.md'))
for name in ('level3/level3_errors.csv', 'level3/level3_errors_cpu_smoke16.csv'):
    p = os.path.join(HERE, name)
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if 'smoke' in name: r['status'] = 'check (CPU numerics)'; r['note'] = 'CPU smoke run, first 16 manifest rows; original features were extracted on GPU with bf16 autocast. ' + r['note']
            summ.append(r)
if not os.path.exists(os.path.join(HERE, 'level3/level3_errors.csv')):
    summ.append(dict(item='Level 3 on GPU (DINOv3 ViT-L/16 block 24, full ABO mass set)', level=3, n_samples=0, max_abs_err='', metric_paper='', metric_replay='',
                     status='pending GPU', note='run replay/visual_properties_layers_scale/level3/run_level3.sh on one GPU, then re-run this script'))
with open(os.path.join(HERE, 'replay_errors.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['item', 'level', 'n_samples', 'max_abs_err', 'metric_paper', 'metric_replay', 'status', 'note']); w.writeheader(); w.writerows(summ)
for s in summ: print(s['item'], s['status'], s['metric_replay'], s['max_abs_err'])
