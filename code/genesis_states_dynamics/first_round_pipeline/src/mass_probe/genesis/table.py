"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import collections
import csv
import json
import statistics
from pathlib import Path

from .data import ROOT
from .store import RESULT_ROOT, feature_key

I2_CSV = ROOT / 'diffusion_encoder/plans/survey/genesis/I2_baseline_results.csv'
MODEL_FULL = {
    'wan21_1p3b': ('Wan2.1-T2V-1.3B', 'Wan2.1-1.3B'),
    'wan21_1p3b_256_17f': ('Wan2.1-T2V-1.3B-256px-17f', 'Wan2.1-1.3B-256-17f'),
    'wow_1p3b': ('WoW-1-Wan-1.3B-2M-mask0', 'WoW-1.3B-mask0'),
    'wow_1p3b_i2v': ('WoW-1-Wan-1.3B-2M-i2v_self', 'WoW-1.3B-i2v'),
    'cosmos25_2b': ('Cosmos-Predict2.5-2B-post-trained', 'Cosmos2.5-2B-post'),
    'cosmos25_2b_pre': ('Cosmos-Predict2.5-2B-pre-trained', 'Cosmos2.5-2B-pre'),
    'vjepa21_vitG': ('V-JEPA2.1-ViT-G', 'VJEPA2.1-G'),
    'vjepa2_vitg_384': ('V-JEPA2-ViT-g-fpc64-384', 'VJEPA2-g384'),
    'sd21_frame': ('SD2.1-base-framewise', 'SD2.1-frame'),
}
COLS = ['model', 'model_short', 'task', 'label', 'input_condition', 'readout', 'split_seed', 'metric_name', 'value', 'ci_low',
        'ci_high', 'ci_type', 'is_primary', 'delta_vs_ref', 'delta_ci_low', 'delta_ci_high', 'ref_condition', 'layer', 'alpha',
        'n_test', 'test_groups', 'n_seeds', 'family', 'mode_raw', 'note', 'source_file']
EXTRA = ['model_id', 'noise_level', 'layer_desc', 'mode_norm']
TRAIN_VAL_RULE = '同一task和seed；选层与超参数只用train/val；指标筛test，不把整个NPZ当测试集'
CONDS = ('ordered', 'static', 'terminal', 'shuffle', 'reverse')


def _read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def _axis_name(folder: Path, layer):
    """(Original non-English docstring omitted in the public release.)"""
    p = folder / 'feature_axis.json'
    if not p.exists() or layer in ('', None):
        return '', ''
    t = _read(p)['table'][int(layer) - 1]
    return t['sigma'] or '', t['block']


def collect_records(model_id: str) -> list[dict]:
    """(Original non-English docstring omitted in the public release.)"""
    base = RESULT_ROOT / model_id
    full = MODEL_FULL.get(model_id, (model_id, model_id))[0]
    out = []

    def rec(family, task, seed, target, mode, summary, future=None, metrics=()):
        out.append(dict(family=family, model=full, task=task, seed=int(seed), target=target, mode=mode,
                        directory=str(summary.parent.relative_to(RESULT_ROOT)), summary=str(summary.relative_to(RESULT_ROOT)),
                        data_manifest='04_索引与验收/实际样本清单.json', data_filter={'task': task, f'split_{seed}': 'test'},
                        train_val_rule=TRAIN_VAL_RULE, future=future, metrics=list(metrics), model_id=model_id,
                        summary_abs=str(summary)))
    for sub in sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []:
        name = sub.name
        if name.startswith('readouts') or name == 'temporal_retrained':
            family = 'temporal_retrained' if name == 'temporal_retrained' else ('readout' if name == 'readouts' else 'readout_' + name[len('readouts_'):].strip('_'))
            for f in sorted(sub.glob('*/*/summary.json')):
                s = _read(f)
                rec(family, s['task'], s['seed'], s['target'], s['mode'], f, metrics=s.get('metrics', {}).keys())
        elif name == 'temporal_fixed':
            for f in sorted(sub.glob('*/*/summary.json')):
                s = _read(f)
                rec('temporal_fixed', s['task'], s['seed'], s['target'], s['mode'], f)
        elif name == 'mlp':
            for f in sorted(sub.glob('*/*/summary.json')):
                s = _read(f)
                rec('mlp', s['task'], s['seed'], s['target'], '', f, metrics=s.get('metrics', {}).keys())
        elif name == 'leace':
            for f in sorted(sub.glob('*/summary.json')):
                s = _read(f)
                rec('leace', s['task'], s['seed'], s['concept'], '', f, future=s['future'], metrics=s['baseline'].keys())
    return out


def _prim(m):
    return 'auroc' if 'auroc' in m else 'angle_mae_deg' if 'angle_mae_deg' in m else 'r2'


def _base_cond(mode):
    for c in CONDS:
        if mode.startswith(c):
            return c
    return mode


def _cond(task, mode):
    """(Original non-English docstring omitted in the public release.)"""
    c = _base_cond(mode)
    return c if mode in (c, feature_key(task, c)) else mode


def mode_norm(task, mode, family=''):
    if family == 'leace':
        return 'ordered_target'
    if not mode:
        return feature_key(task, 'ordered')
    c = _base_cond(mode)
    return feature_key(task, c) if mode == c else mode


def rows_from_records(records: list[dict]) -> list[dict]:
    """(Original non-English docstring omitted in the public release.)"""
    rows = []
    for r in records:
        fam, task, seed, tgt, mode = r['family'], r['task'], r['seed'], r['target'], r['mode']
        f = Path(r['summary_abs'])
        s = _read(f)
        mid = r['model_id']
        common = dict(model=r['model'], model_short=MODEL_FULL.get(mid, (mid, mid))[1], task=task, label=tgt, split_seed=seed,
                      family=fam, source_file='genesis_probe/' + r['summary'], model_id=mid, mode_norm=mode_norm(task, mode, fam))
        if s.get('status', 'complete') != 'complete' and fam != 'leace':
            rows.append(dict(**common, input_condition=_cond(task, mode) if mode else 'ordered', readout='', metric_name='status',
                             value='', note=s.get('status'), mode_raw=mode))
            continue
        if fam.startswith('readout') or fam == 'temporal_retrained' or fam == 'mlp':
            m = s['metrics']; pm = _prim(m); bs = s.get('bootstrap', {})
            cond = _cond(task, mode) if fam != 'mlp' else 'ordered'
            readout = s.get('head_kind', '') if fam.startswith('readout') else 'mlp128' if fam == 'mlp' else 'retrained_' + s.get('head_kind', '')
            delta = {}
            if fam == 'mlp' and 'mlp_minus_ridge_ci' in s and s['mlp_minus_ridge_ci'].get('interval95'):
                iv = s['mlp_minus_ridge_ci']['interval95']
                delta = dict(delta_ci_low=iv[0], delta_ci_high=iv[1], ref_condition='ordered_ridge_or_logistic')
            st = s.get('setting', {})
            sig, blk = _axis_name(f.parent.parent, st.get('layer'))
            for k, v in m.items():
                if k == 'pair_direction_groups':
                    continue
                ci = bs.get('interval95') if bs.get('metric') == k else None
                rows.append(dict(**common, input_condition=cond, readout=readout, metric_name=k, value=v,
                                 ci_low=ci[0] if ci else '', ci_high=ci[1] if ci else '', ci_type='group_bootstrap95' if ci else '',
                                 is_primary=int(k == pm), layer=st.get('layer', ''), alpha=st.get('alpha', ''),
                                 n_test=s.get('test_samples', ''), test_groups=s.get('test_groups', ''), mode_raw=mode,
                                 noise_level=sig, layer_desc=blk, **(delta if k == pm else {})))
        elif fam == 'temporal_fixed':
            m = s['fixed_metrics']; pm = _prim(m); ci = (s.get('fixed_minus_normal_ci') or {}).get('interval95')
            nd = Path(s['normal_dir']) if s.get('normal_dir') else None
            sig, blk = _axis_name(nd, s.get('fixed_layer')) if nd else ('', '')
            for k, v in m.items():
                if k == 'pair_direction_groups':
                    continue
                extra = {}
                if k == pm and ci and v is not None and s['normal_metrics'].get(k) is not None:
                    extra = dict(delta_vs_ref=v - s['normal_metrics'][k], delta_ci_low=ci[0], delta_ci_high=ci[1], ref_condition='ordered_normal_head')
                rows.append(dict(**common, input_condition=_base_cond(mode), readout='fixed_head', metric_name=k, value=v,
                                 is_primary=int(k == pm), layer=s.get('fixed_layer', ''), test_groups=s.get('test_groups', ''),
                                 mode_raw=mode, noise_level=sig, layer_desc=blk, **extra))
        elif fam == 'leace':
            st = s['setting']; iv = s.get('intervals', {})
            sig, blk = _axis_name(RESULT_ROOT / mid / 'readouts' / f"{task}_{seed}_pca16_{feature_key(task, 'ordered')}", st.get('layer'))

            def L(name, v, lo='', hi='', ct=''):
                rows.append(dict(**common, input_condition='ordered', readout='leace_rank1', metric_name=name, value=v, ci_low=lo,
                                 ci_high=hi, ci_type=ct, is_primary=0, layer=st.get('layer', ''), alpha=st.get('alpha', ''),
                                 n_test=s.get('test_videos', ''), test_groups=s.get('test_groups', ''),
                                 mode_raw=f"{s['concept']}->{s['future']}", noise_level=sig, layer_desc=blk))
            d = iv.get('drop_r2_95', ['', '']); g = iv.get('donor_mae_improvement95', ['', ''])
            L('future_r2_baseline', s['baseline']['r2'])
            L('future_r2_erased', s['erased']['r2'])
            L('future_r2_drop', s['baseline']['r2'] - s['erased']['r2'], d[0], d[1], 'group_bootstrap95')
            L('swap_donor_mae_improvement', s['swap']['original_donor_mae'] - s['swap']['donor_mae'], g[0], g[1], 'group_bootstrap95')
            L('swap_direction_accuracy', s['swap']['direction_accuracy'])
            L('concept_r2_baseline', s['concept_readout']['baseline_r2'])
            L('concept_r2_erased_fixed_head', s['concept_readout']['erased_fixed_head_r2'])
            L('aux_' + s['aux']['target'] + '_r2_baseline', s['aux']['baseline_r2'])
            L('aux_' + s['aux']['target'] + '_r2_erased', s['aux']['erased_r2'])
            for kind, cs in s['control_summary'].items():
                L(f'ctrl_{kind}_erased_r2_median', cs['erased_r2_median'])
                L(f'ctrl_{kind}_erasure_more_damaging_fraction', cs['erasure_more_damaging_fraction'])
            L('future_head_qualified', int(bool(s.get('future_head_qualified'))))
    ref = {(r['model'], r['task'], r['label'], r['split_seed']): r['value'] for r in rows
           if r['family'] == 'readout' and r['input_condition'] == 'ordered' and r.get('is_primary') == 1}
    ref_sig = {(r['model'], r['task'], r['label'], r['split_seed']): r['value'] for r in rows
               if r['family'] == 'readout_sigstar' and r['input_condition'] == 'ordered' and r.get('is_primary') == 1}
    for r in rows:
        if r.get('is_primary') == 1 and r.get('delta_vs_ref', '') == '' and not (r['family'] == 'readout' and r['input_condition'] == 'ordered'):
            k = (r['model'], r['task'], r['label'], r['split_seed'])
            use_sig = k in ref_sig and r['family'] != 'readout_sigstar' and (
                r['family'] in ('mlp', 'temporal_retrained') or r['input_condition'] in ('static', 'terminal'))
            rv = ref_sig.get(k) if use_sig else ref.get(k)
            if rv is not None and r['value'] is not None:
                r['delta_vs_ref'] = r['value'] - rv
                if not r.get('ref_condition') or use_sig:
                    r['ref_condition'] = 'ordered_normal_readout_at_selected_sigma' if use_sig else 'ordered_normal_readout'
    nz = {(r['model'], r['family'], r['mode_raw'], r['split_seed']) for r in rows
          if r['label'] == 'direction' and r['metric_name'] == 'near_zero_prediction_fraction' and float(r['value']) >= 0.5}
    for r in rows:
        if r['label'] == 'direction' and (r['model'], r['family'], r['mode_raw'], r['split_seed']) in nz:
            r['note'] = 'direction_undefined_near_zero_vector(angle_mae_deg=90_is_artifact)'
    agg = collections.defaultdict(list)
    for r in rows:
        if (r.get('is_primary') == 1 or r['family'] == 'leace') and r.get('value') not in ('', None):
            key = (r['model'], r['model_short'], r['task'], r['label'], r['input_condition'], r['readout'], r['metric_name'], r['family'])
            agg[key].append(r)
    for key, rs in agg.items():
        rs = sorted(rs, key=lambda z: z['split_seed'])
        vals = [x['value'] for x in rs]
        dv = [x['delta_vs_ref'] for x in rs if x.get('delta_vs_ref', '') != '']
        rows.append(dict(model=key[0], model_short=key[1], task=key[2], label=key[3], input_condition=key[4], readout=key[5],
                         split_seed='mean3', metric_name=key[6], value=statistics.mean(vals), ci_low=min(vals), ci_high=max(vals),
                         ci_type='seed_min_max', is_primary=1 if key[7] != 'leace' else 0, family=key[7],
                         layer='/'.join(str(x.get('layer', '')) for x in rs), delta_vs_ref=statistics.mean(dv) if len(dv) == len(vals) else '',
                         note=rs[0].get('note', ''), source_file=';'.join(x['source_file'] for x in rs), n_seeds=len(vals),
                         model_id=rs[0]['model_id'], mode_norm=rs[0]['mode_norm'],
                         noise_level='/'.join(str(x.get('noise_level', '')) for x in rs),
                         layer_desc='/'.join(str(x.get('layer_desc', '')) for x in rs)))
    return rows


def baseline_rows(path=I2_CSV) -> list[dict]:
    """(Original non-English docstring omitted in the public release.)"""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        m = r['mode_raw']
        if r['family'] == 'leace' or '->' in m:
            r['mode_norm'] = 'ordered_target'
        elif r['split_seed'] == 'mean3' or not m:
            r['mode_norm'] = feature_key(r['task'], r['input_condition']) if r['input_condition'] in CONDS else r['input_condition']
        else:
            r['mode_norm'] = mode_norm(r['task'], m, r['family'])
    return rows


def build_csv(model_ids: list[str], out_csv: Path, index_json: Path | None = None, include_baseline: bool = True) -> dict:
    """(Original non-English docstring omitted in the public release.)"""
    records = [r for m in model_ids for r in collect_records(m)]
    new = rows_from_records(records)
    base = baseline_rows() if include_baseline else []
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(out_csv.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS + EXTRA, extrasaction='ignore')
        w.writeheader()
        for r in base + new:
            w.writerow({c: r.get(c, '') for c in COLS + EXTRA})
    tmp.replace(out_csv)
    if index_json is not None:
        from .store import dump_json
        dump_json(index_json, [{k: v for k, v in r.items() if k != 'summary_abs'} for r in records])
    return dict(baseline_rows=len(base), new_rows=len(new), records=len(records))
