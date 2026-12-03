"""Cylinder drop-group sensitivity; never writes main results or features.

Python smoke API: run_sensitivity(model, rows, x, axis, out, main_root=...,
    exclude_groups=..., device='cpu', mock=True, alphas=(1.,), wds=(.1,), epochs=(2,)).
Both mock output and fixture main_root must be under T6/M/mock. The production
CLI always uses the original features, main results, seeds and complete D8 grid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '4')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import m_cls as MC

T6 = HERE.parents[1]
RESULTS = T6 / 'results/genesis_material'
DEFAULT_OUT = RESULTS / 'sensitivity_cylinder_drop11'
DROP = (4, 6, 12, 15, 22, 23, 28, 38, 41, 43, 47)
MODELS = ('dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b')


def _within(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source(path, root):
    path = Path(path).resolve()
    if not _within(path, root) or not path.is_file():
        raise ValueError(f'Invalid main-result source: {path}')
    return dict(path=str(path), sha256=_sha(path))


def _grid_validate(reader, xx, y, tr, va, seed, idx, k, device, alphas, wds, epochs):
    """This phase has no test mask, predictions or train+val fit."""
    grid = []
    if reader == 'ridge':
        torch = MC._torch(device)
        with torch.inference_mode():
            xt = torch.as_tensor(np.asarray(xx, dtype=np.float64), device=device)
            ti = torch.as_tensor(np.flatnonzero(tr), device=device)
            vi = torch.as_tensor(np.flatnonzero(va), device=device)
            target = torch.as_tensor(np.eye(k)[y[tr]], device=device)
            prep = MC._gpu_prep_fit(xt[ti], torch)
            z = MC._gpu_transform(prep, xt)
            zt, zv = z[ti], z[vi]
            for alpha in alphas:
                scores = MC._ridge_score(MC._ridge_fit(zt, target, alpha, torch), zv).cpu().numpy()
                metric = MC._metric(y[va], scores, k, reader)
                grid.append(dict(alpha=float(alpha), val_balanced_accuracy=metric['balanced_accuracy'], val_loss=metric['loss']))
        best = min(grid, key=lambda g: (-g['val_balanced_accuracy'], g['val_loss'], -g['alpha']))
        config = dict(alpha=best['alpha'])
    else:
        prep = MC._np_prep_fit(xx[tr])
        z = MC._np_transform(prep, xx)
        zt, zv = z[tr], z[va]
        for wd in wds:
            fits = MC._mlp_train(zt, y[tr], seed + idx + 1, wd, epochs, zv, k, device)
            for ep in epochs:
                metric = MC._metric(y[va], fits[int(ep)]['scores'], k, reader)
                grid.append(dict(wd=float(wd), epochs=int(ep), val_balanced_accuracy=metric['balanced_accuracy'], val_loss=metric['loss']))
        best = min(grid, key=lambda g: (-g['val_balanced_accuracy'], g['val_loss'], g['epochs'], -g['wd']))
        config = dict(wd=best['wd'], epochs=best['epochs'], init_seed=seed + idx + 1)
    return dict(idx=idx, val_balanced_accuracy=best['val_balanced_accuracy'], val_loss=best['val_loss'], grid=grid, **config)


def _refit(reader, xx, y, dev, eval_mask, config, seed, idx, k, device):
    """Fit selected configuration on train+val, score only the requested rows."""
    if reader == 'ridge':
        torch = MC._torch(device)
        with torch.inference_mode():
            xt = torch.as_tensor(np.asarray(xx, dtype=np.float64), device=device)
            di = torch.as_tensor(np.flatnonzero(dev), device=device)
            ei = torch.as_tensor(np.flatnonzero(eval_mask), device=device)
            target = torch.as_tensor(np.eye(k)[y[dev]], device=device)
            prep = MC._gpu_prep_fit(xt[di], torch)
            rz = MC._gpu_transform(prep, xt)
            head = MC._ridge_fit(rz[di], target, config['alpha'], torch)
            scores = MC._ridge_score(head, rz[ei]).cpu().numpy()
            saved = MC._numpy_dict(dict(**prep, **head))
    else:
        init = seed + idx + 1
        if int(config['init_seed']) != init:
            raise ValueError('MLP initialization must use original axis idx')
        prep = MC._np_prep_fit(xx[dev])
        rz = MC._np_transform(prep, xx)
        fit = MC._mlp_train(rz[dev], y[dev], init, config['wd'], [config['epochs']],
                            rz[eval_mask], k, device)[config['epochs']]
        scores, saved = fit['scores'], dict(**prep, **fit['params'])
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite refit scores')
    return scores, saved


def _head_config(reader, rec):
    return {key: rec[key] for key in (('alpha',) if reader == 'ridge' else ('wd', 'epochs', 'init_seed'))}


def _store_prediction(path, rows, y, mask, scores, seed, k, reader):
    metric = MC._metric(y[mask], scores, k, reader)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, scores=scores, prediction=scores.argmax(1), truth=y[mask],
                        original_indices=np.flatnonzero(mask), episode_id=np.array([str(r['episode_id']) for r, keep in zip(rows, mask) if keep]),
                        split=np.array(['test'] * int(mask.sum())), seed=seed,
                        test_confusion_matrix=np.array(metric['confusion_matrix']))
    return metric


def _cell(reader, mode, idx, axis, records, main_values, main_layer):
    values = [rec['test_balanced_accuracy'] for rec in records]
    return dict(readout=reader, mode=mode, common_idx=int(idx), common_layer=MC.layer_number(axis[idx]), common_axis=axis[idx],
                main_common_layer=main_layer, test_balanced_accuracy_per_seed=values,
                test_balanced_accuracy_mean3=float(np.mean(values)), main_test_balanced_accuracy_per_seed=list(main_values),
                main_test_balanced_accuracy_mean3=float(np.mean(main_values)),
                delta=float(np.mean(values) - np.mean(main_values)), test_samples=[r['test_samples'] for r in records],
                confusion_matrix=np.sum([r['test_confusion_matrix'] for r in records], axis=0).tolist(), splits=records)


def _main_fixture(model, rows, x, axis, main_root, device):
    """Validate common layers and replay original Fixed/Refit source predictions."""
    base = Path(main_root) / 'per_model' / model
    for marker in (base / 'normal/HEADS_VERIFIED', base / 'cylinder/HEADS_VERIFIED', base / 'FIXED_DONE'):
        if not marker.is_file():
            raise ValueError(f'Missing main completion marker: {marker}')
    paths = [base / cond / f'layerwise_{model}.json' for cond in ('normal', 'cylinder')] + [base / 'fixed.json']
    normal, cylinder, fixed = [json.loads(path.read_text()) for path in paths]
    sources = [_source(path, base) for path in paths]
    y, names, actual = MC.labels(rows)
    for result in (normal, cylinder):
        if result['model'] != model or result['axis'] != axis or result['seeds'] != list(MC.SEEDS) or result['classes'] != names or result['class_indices'] != actual:
            raise ValueError('Main result axis/seeds/class mapping mismatch')
    if fixed['seeds'] != list(MC.SEEDS) or fixed['classes'] != names or fixed['class_indices'] != actual:
        raise ValueError('Fixed class/seeds mismatch')
    replay = {}
    for reader in ('ridge', 'mlp'):
        fixed_cells = [c for c in fixed['cells'] if c['cond'] == 'cylinder' and c['readout'] == reader and c['mode'].lower() == 'fixed']
        if len(fixed_cells) != 1:
            raise ValueError('Expected one main Fixed cylinder cell')
        fc = fixed_cells[0]
        nr = normal['readers'][reader]
        if fc['idx'] != nr['common_idx'] or fc['layer'] != nr['common_layer']:
            raise ValueError('Fixed layer does not originate in main normal common layer')
        for mode, result in (('fixed', normal), ('control', cylinder)):
            rd = result['readers'][reader]
            idx = int(rd['common_idx'])
            if rd['common_layer'] != MC.layer_number(axis[idx]):
                raise ValueError('Main layer/axis mismatch')
            for si, seed in enumerate(MC.SEEDS):
                rec = rd['splits'][str(seed)]['layers'][idx]
                if rec['idx'] != idx or rec['axis'] != axis[idx]:
                    raise ValueError('Main layer record mismatch')
                hp = Path(rec['head_path']).resolve()
                pp = Path(fc['prediction_paths'][si] if mode == 'fixed' else rec['prediction_path']).resolve()
                hs, ps = _source(hp, base), _source(pp, base)
                if not _within(hp, base / ('normal' if mode == 'fixed' else 'cylinder') / 'heads'):
                    raise ValueError('Main head does not belong to its declared source condition')
                with np.load(hp, allow_pickle=False) as h:
                    if int(h['idx']) != idx or int(h['seed']) != seed or str(h['head_kind']) != reader or int(h['K']) != len(names):
                        raise ValueError('Source head identity mismatch')
                    if any(h[key].item() != value for key, value in _head_config(reader, rec).items()):
                        raise ValueError('Source head hyperparameters differ from main JSON')
                    if list(h['classes']) != names or list(h['class_indices']) != actual:
                        raise ValueError('Source head classes mismatch')
                scores = MC.predict(hp, x[:, idx], device=device)
                _, _, te, split = MC.split_masks(rows, seed, y)
                with np.load(pp, allow_pickle=False) as pred:
                    if not np.array_equal(pred['episode_id'], [str(r['episode_id']) for r in rows]) or not np.array_equal(pred['truth'], y) or not np.array_equal(pred['split'], split):
                        raise ValueError('Main prediction rows/split/truth mismatch')
                    if mode == 'fixed' and (Path(str(pred['head_path'])).resolve() != hp or int(pred['layer_idx']) != idx):
                        raise ValueError('Fixed prediction head provenance mismatch')
                    score_diff = float(np.max(np.abs(scores.astype(np.float64) - pred['scores'].astype(np.float64))))
                    if not np.array_equal(scores.argmax(1), pred['prediction']) or score_diff > 1e-9:
                        raise AssertionError(f'Main head replay mismatch ({mode}, {reader}, {seed}): {score_diff}')
                metric = MC._metric(y[te], scores[te], len(names), reader)
                expected = fc['test_balanced_accuracy_per_seed'][si] if mode == 'fixed' else rd['test_balanced_accuracy'][si]
                main_values = fc['test_balanced_accuracy_per_seed'] if mode == 'fixed' else rd['test_balanced_accuracy']
                main_mean = fc['test_balanced_accuracy_mean3'] if mode == 'fixed' else rd['mean_test_balanced_accuracy']
                if abs(float(np.mean(main_values)) - main_mean) > 1e-9:
                    raise ValueError('Main JSON mean differs from seed scores')
                if abs(metric['balanced_accuracy'] - expected) > 1e-9:
                    raise AssertionError('Main JSON score disagrees with prediction/head')
                replay[(mode, reader, seed)] = dict(scores=scores, head=hs, prediction=ps, idx=idx,
                                                   replay_max_abs_diff=score_diff, config=_head_config(reader, rec))
        replay[('fixed_cell', reader)] = fc
    return base, normal, cylinder, replay, sources


def _run_sensitivity(model, rows, x, axis, out, *, main_root=RESULTS, exclude_groups=DROP, device='cuda',
                     self_check=False, alphas=MC.ALPHAS, wds=MC.WDS, epochs=MC.EPOCHS, mock=False, artifact_dir=None):
    """Execute isolated sensitivity or no-exclusion reproduction; writes out/model.

    self_check strictly reuses each main cylinder common-layer configuration;
    validation grid is recomputed at that layer and checked against main selection. It refits
    with original idx and compares all scores, predictions and test metrics.
    Run self-check before the formal analysis in a separate output directory.
    """
    rows, axis, x = list(rows), list(axis), np.asarray(x)
    out, main_root = Path(out).resolve(), Path(main_root).resolve()
    if model not in MODELS or Path(model).name != model:
        raise ValueError('Unsupported model')
    if mock:
        if not all(_within(p, T6 / 'M/mock') for p in (out, main_root)):
            raise ValueError('Mock output and main fixture must both be under T6/M/mock')
    elif main_root != RESULTS.resolve() or not _within(out, DEFAULT_OUT):
        raise ValueError('Production sources/output must use dedicated sensitivity paths')
    if _within(out, main_root / 'per_model') or _within(main_root, out):
        raise ValueError('Output may not overlap main sources')
    if not mock and (tuple(alphas), tuple(wds), tuple(epochs)) != (MC.ALPHAS, MC.WDS, MC.EPOCHS):
        raise ValueError('Production requires full D8 hyperparameter grids')
    od = Path(artifact_dir) if artifact_dir is not None else out / model
    if not _within(od, out):
        raise ValueError('Artifacts must remain in sensitivity output root')
    od.mkdir(parents=True, exist_ok=True)
    (od / 'SENS_DONE').unlink(missing_ok=True)
    (od / 'SENS_FAIL').unlink(missing_ok=True)
    report = dict(model=model, cond='cylinder', seeds=list(MC.SEEDS), self_check=bool(self_check), mock=bool(mock),
                  grid=dict(alphas=list(alphas), wds=list(wds), epochs=list(epochs)), axis=axis, cells=[])
    try:
        if x.ndim != 3 or x.shape[:2] != (len(rows), len(axis)) or not np.isfinite(x).all():
            raise ValueError('Expected finite N×L×D features')
        if len(set(axis)) != len(axis) or len({r['episode_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate axis or episodes')
        if not alphas or min(alphas) <= 0 or not wds or min(wds) < 0 or not epochs or min(epochs) < 1:
            raise ValueError('Invalid grid')
        base, normal, cylinder, replay, sources = _main_fixture(model, rows, x, axis, main_root, device)
        y, names, actual = MC.labels(rows)
        k = len(names)
        excluded = [] if self_check else sorted(set(int(g) for g in exclude_groups))
        keep = np.array([int(r['group']) not in excluded for r in rows])
        if not mock and (len(rows) != 288 or k != 6 or (not self_check and (excluded != list(DROP) or int(keep.sum()) != 222))):
            raise ValueError('Production dataset/drop-group invariants failed')
        masks = {}
        retained_rows = [r for r, use in zip(rows, keep) if use]
        retained_y = y[keep]
        for seed in MC.SEEDS:
            MC.split_masks(retained_rows, seed, retained_y)
            tr, va, te, _ = MC.split_masks(rows, seed, y)
            masks[seed] = (tr & keep, va & keep, te & keep)
        if not mock and not self_check and [int(masks[s][2].sum()) for s in MC.SEEDS] != [54, 60, 42]:
            raise ValueError('Expected original splits with 54/60/42 test rows')
        report.update(n_original=len(rows), n_samples=int(keep.sum()), excluded_groups=excluded,
                      requested_exclude_groups=list(exclude_groups), K=k, classes=names, class_indices=actual,
                      device=device, sources=sources, original_groups=sorted({int(r['group']) for r in rows}),
                      retained_groups=sorted({int(r['group']) for r in retained_rows}),
                      protocol='D18/D8 original splits minus groups; validation-only grid/common layer; selected layer train+val refit; one test evaluation',
                      self_check_policy='recompute full validation grid at main cylinder common layer; verify selected config and validation metrics; refit original seed+idx+1; no exclusion; all-row scores and test BA tolerance 1e-9',
                      split_counts={str(s): dict(zip(('train', 'val', 'test'), [int(m.sum()) for m in masks[s]])) for s in MC.SEEDS})
        for reader in ('ridge', 'mlp'):
            for mode in ('fixed', 'control'):
                records = []
                main_rd = (normal if mode == 'fixed' else cylinder)['readers'][reader]
                idx = main_rd['common_idx']
                main_values = (replay[('fixed_cell', reader)]['test_balanced_accuracy_per_seed'] if mode == 'fixed'
                               else main_rd['test_balanced_accuracy'])
                for seed in MC.SEEDS:
                    item = replay[(mode, reader, seed)]
                    te = masks[seed][2]
                    hp = od / mode / 'heads' / reader / f'{seed}.npz'
                    hp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(item['head']['path'], hp)
                    pp = od / mode / 'predictions' / reader / f'{seed}.npz'
                    metric = _store_prediction(pp, rows, y, te, item['scores'][te], seed, k, reader)
                    records.append(dict(seed=seed, test_samples=int(te.sum()), test_balanced_accuracy=metric['balanced_accuracy'],
                                        test_confusion_matrix=metric['confusion_matrix'], head_path=str(hp), prediction_path=str(pp),
                                        source_head=item['head'], source_prediction=item['prediction'], replay_max_abs_diff=item['replay_max_abs_diff']))
                report['cells'].append(_cell(reader, mode, idx, axis, records, main_values, main_rd['common_layer']))
        for reader in ('ridge', 'mlp'):
            main_rd = cylinder['readers'][reader]
            validation = {str(seed): [] for seed in MC.SEEDS}
            if self_check:
                idx = main_rd['common_idx']
                for seed in MC.SEEDS:
                    original = main_rd['splits'][str(seed)]['layers'][idx]
                    tr, va, _ = masks[seed]
                    checked = _grid_validate(reader, x[:, idx], y, tr, va, seed, idx, k, device, alphas, wds, epochs)
                    check = dict(seed=seed, readout=reader, idx=idx,
                                 config_matches=_head_config(reader, checked) == _head_config(reader, original),
                                 val_ba_abs_diff=abs(checked['val_balanced_accuracy'] - original['val_balanced_accuracy']),
                                 val_loss_abs_diff=abs(checked['val_loss'] - original['val_loss']))
                    report.setdefault('validation_checks', []).append(check)
                    if not check['config_matches'] or max(check['val_ba_abs_diff'], check['val_loss_abs_diff']) > 1e-9:
                        raise AssertionError(f'Self-check validation selection mismatch: {check}')
                    checked.update(axis=axis[idx], layer=MC.layer_number(axis[idx]), source_config=_head_config(reader, original))
                    validation[str(seed)] = [checked]
            else:
                for seed in MC.SEEDS:
                    tr, va, _ = masks[seed]
                    for idx in range(len(axis)):
                        print(json.dumps(dict(stage='sensitivity_validation', model=model, readout=reader, seed=seed, idx=idx)), flush=True)
                        rec = _grid_validate(reader, x[:, idx], y, tr, va, seed, idx, k, device, alphas, wds, epochs)
                        rec.update(axis=axis[idx], layer=MC.layer_number(axis[idx]))
                        validation[str(seed)].append(rec)
                means = [(float(np.mean([validation[str(s)][i]['val_balanced_accuracy'] for s in MC.SEEDS])),
                          float(np.mean([validation[str(s)][i]['val_loss'] for s in MC.SEEDS]))) for i in range(len(axis))]
                idx = min(range(len(axis)), key=lambda i: (-means[i][0], means[i][1], MC.layer_number(axis[i]), i))
            _json(od / 'refit' / f'validation_{reader}.json', dict(common_idx=idx, common_layer=MC.layer_number(axis[idx]), splits=validation,
                                                               config_policy='main common layer full grid reproduced and selected config checked' if self_check else 'complete D8 validation grid'))
            records = []
            for si, seed in enumerate(MC.SEEDS):
                tr, va, te = masks[seed]
                selected = validation[str(seed)][0 if self_check else idx]
                config = _head_config(reader, selected)
                ev = np.ones(len(rows), dtype=bool)
                scores, saved = _refit(reader, x[:, idx], y, tr | va, ev, config, seed, idx, k, device)
                hp = od / 'refit/heads' / reader / f'{seed}.npz'
                hp.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(hp, **saved, head_kind=reader, K=k, classes=np.array(names), class_indices=np.array(actual),
                                    device=str(device), seed=seed, idx=idx, layer=MC.layer_number(axis[idx]), axis=axis[idx], **config)
                replay_scores = MC.predict(hp, x[ev, idx], device=device)
                if not np.array_equal(replay_scores, scores):
                    raise AssertionError('Sensitivity refit saved-head replay differs')
                check = {}
                if self_check:
                    original = replay[('control', reader, seed)]['scores']
                    diff = float(np.max(np.abs(scores.astype(np.float64) - original.astype(np.float64))))
                    pred_diff = int(np.count_nonzero(scores.argmax(1) != original.argmax(1)))
                    check.update(max_abs_score_diff=diff, prediction_mismatches=pred_diff)
                    if diff > 1e-9 or pred_diff:
                        report.setdefault('failed_checks', []).append(dict(readout=reader, seed=seed, **check))
                        raise AssertionError(f'Self-check mismatch: {reader} {seed} {check}')
                test_scores = scores[te]
                pp = od / 'refit/predictions' / reader / f'{seed}.npz'
                metric = _store_prediction(pp, rows, y, te, test_scores, seed, k, reader)
                if self_check:
                    check['test_ba_abs_diff'] = abs(metric['balanced_accuracy'] - main_rd['test_balanced_accuracy'][si])
                    if check['test_ba_abs_diff'] > 1e-9:
                        raise AssertionError(f'Self-check test BA mismatch: {check}')
                records.append(dict(seed=seed, idx=idx, config=config, test_samples=int(te.sum()),
                                    test_balanced_accuracy=metric['balanced_accuracy'], test_confusion_matrix=metric['confusion_matrix'],
                                    head_path=str(hp), prediction_path=str(pp), **check))
            report['cells'].append(_cell(reader, 'refit', idx, axis, records, main_rd['test_balanced_accuracy'], main_rd['common_layer']))
        report['ok'] = True
        _json(od / 'sensitivity.json', report)
        (od / 'SENS_DONE').write_text('Self-check passed\n' if self_check else 'Sensitivity complete; original splits and validation-only selection\n')
        return report
    except Exception as exc:
        report.update(ok=False, error=repr(exc), traceback=traceback.format_exc())
        _json(od / 'sensitivity.json', report)
        (od / 'SENS_FAIL').write_text(report['traceback'])
        (od / 'SENS_DONE').unlink(missing_ok=True)
        raise



def run_sensitivity(model, rows, x, axis, out, *, main_root=RESULTS, exclude_groups=DROP, device='cuda',
                    self_check=False, alphas=MC.ALPHAS, wds=MC.WDS, epochs=MC.EPOCHS, mock=False):
    """Run sensitivity; self_check=True first reproduces main, then drops groups.

    Main reproduction artifacts live in out/model/self_check. A failed check
    writes out/model/SENS_FAIL and prevents sensitivity/SENS_DONE. The final
    out/model/sensitivity.json always describes the excluded-group analysis.
    Reduced grids and in-memory features are supported only with mock=True.
    """
    out, main_root = Path(out).resolve(), Path(main_root).resolve()
    if mock:
        if not all(_within(p, T6 / 'M/mock') for p in (out, main_root)):
            raise ValueError('Mock output and fixtures must be under T6/M/mock')
    elif main_root != RESULTS.resolve() or not _within(out, DEFAULT_OUT):
        raise ValueError('Production sources/output must use dedicated sensitivity paths')
    if model not in MODELS or _within(out, main_root / 'per_model') or _within(main_root, out):
        raise ValueError('Invalid model or overlapping output/main paths')
    od = out / model
    od.mkdir(parents=True, exist_ok=True)
    (od / 'SENS_DONE').unlink(missing_ok=True)
    (od / 'SENS_FAIL').unlink(missing_ok=True)
    kwargs = dict(main_root=main_root, exclude_groups=exclude_groups, device=device,
                  alphas=alphas, wds=wds, epochs=epochs, mock=mock)
    if self_check:
        try:
            _run_sensitivity(model, rows, x, axis, out, self_check=True,
                             artifact_dir=od / 'self_check', **kwargs)
        except Exception as exc:
            report = dict(model=model, cond='cylinder', ok=False, self_check=False,
                          self_check_passed=False, error=repr(exc), traceback=traceback.format_exc(),
                          self_check_report=str(od / 'self_check/sensitivity.json'))
            _json(od / 'sensitivity.json', report)
            (od / 'SENS_FAIL').write_text(report['traceback'])
            raise
    report = _run_sensitivity(model, rows, x, axis, out, self_check=False, **kwargs)
    report.update(self_check_requested=bool(self_check), self_check_passed=True if self_check else None,
                  self_check_report=str(od / 'self_check/sensitivity.json') if self_check else None)
    _json(od / 'sensitivity.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--cond', default='cylinder', choices=('cylinder',))
    parser.add_argument('--exclude-groups', default=','.join(map(str, DROP)))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    import mfeat as MF
    rows = MF.rows('material', MF.WINDOW[args.model], 'cylinder')
    x, axis = MF.load(args.model, MF.WINDOW[args.model], 'cylinder', rows)
    run_sensitivity(args.model, rows, x, axis, args.out,
                    exclude_groups=tuple(int(v) for v in args.exclude_groups.split(',') if v),
                    self_check=args.self_check, device=args.device)


if __name__ == '__main__':
    main()
