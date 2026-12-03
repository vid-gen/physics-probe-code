"""Genesis material classification, D8/D9.

Ridge: GPU fp64 standardisation/PCA16/SVD ridge on one-hot labels.
MLP: original numpy fp64 Representation, float32 16->128->K, CPU RNG
initialisation seed+axis_idx+1, full-batch AdamW/CE on requested device.
Every layer/split has a standalone refitted head and predictions. Only validation
selects hyperparameters and common layer. ``predict`` returns class scores
(ridge outputs or MLP logits), so argmax gives the encoded class.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np

SEEDS = (91801, 91802, 91803)
ALPHAS = (.001, .01, .1, 1., 10., 100., 1000.)
WDS = (.01, .1, 1.)
EPOCHS = (100, 200, 400, 800, 1600)


def _torch(device):
    import torch
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def layer_number(name):
    name = str(name).split('/')[-1]
    if name == 'enc':
        return 0
    match = re.fullmatch(r'blocks\.(\d+)', name)
    if match:
        return int(match[1]) + 1
    match = re.fullmatch(r'L(\d+)', name)
    if match:
        return int(match[1])
    if name.isdigit():
        return int(name)
    raise ValueError(f'Unrecognised layer axis: {name}')


def _dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def labels(rows):
    """Encode actual manifest indices; removed classes need not be contiguous."""
    vals = [r['material_idx'] for r in rows]
    actual = sorted(set(int(v) for v in vals))
    mapping = {v: i for i, v in enumerate(actual)}
    names = []
    for v in actual:
        ns = {str(r.get('material', v)) for r in rows if int(r['material_idx']) == v}
        if len(ns) != 1:
            raise ValueError(f'Conflicting material names for class {v}: {ns}')
        names.append(ns.pop())
    if len(actual) < 2:
        raise ValueError('Classification requires at least two classes')
    return np.array([mapping[int(v)] for v in vals], dtype=np.int64), names, actual


def split_masks(rows, seed, y=None):
    def value(r):
        return r['splits'].get(str(seed), r['splits'].get(seed)) if 'splits' in r else r.get(f'split_{seed}')
    split = np.array([value(r) for r in rows])
    if set(split) != {'train', 'val', 'test'}:
        raise ValueError(f'Invalid/empty split for {seed}: {set(split)}')
    masks = tuple(split == n for n in ('train', 'val', 'test'))
    if min(m.sum() for m in masks) < 2:
        raise ValueError('Each split requires at least two samples')
    for key in ('group', 'trajectory_id'):
        if not all(key in r for r in rows):
            continue
        values = [str(r[key]) for r in rows]
        if key == 'group':
            values = [str(r.get('design', '')) + ':' + v for r, v in zip(rows, values)]
        for i in range(3):
            for j in range(i):
                if set(np.array(values)[masks[i]]) & set(np.array(values)[masks[j]]):
                    raise ValueError(f'{key} leaks across splits for {seed}')
    if y is not None:
        classes = set(y)
        for name, mask in zip(('train', 'val', 'test'), masks):
            if set(y[mask]) != classes:
                raise ValueError(f'{name} split {seed} does not contain every class')
    return (*masks, split)


def confusion(y, pred, k):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if y.shape != pred.shape or not len(y):
        raise ValueError('Nonempty equally shaped truth/prediction required')
    if min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= k:
        raise ValueError('Class index out of range')
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def balanced_accuracy(y, pred, k):
    cm = confusion(y, pred, k)
    if np.any(cm.sum(1) == 0):
        raise ValueError('Balanced accuracy requires every class in evaluation')
    return float(np.mean(np.diag(cm) / cm.sum(1)))


def _metric(y, scores, k, kind):
    pred = scores.argmax(1)
    if kind == 'ridge':
        loss = np.mean((scores - np.eye(k)[y]) ** 2)
    else:
        s = np.asarray(scores, dtype=np.float64)
        m = s.max(1)
        loss = np.mean(np.log(np.exp(s - m[:, None]).sum(1)) + m - s[np.arange(len(y)), y])
    return dict(balanced_accuracy=balanced_accuracy(y, pred, k), loss=float(loss),
                confusion_matrix=confusion(y, pred, k).tolist())


def _np_prep_fit(x):
    x = np.asarray(x, dtype=np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    _, _, vt = np.linalg.svd((x - mean) / scale, full_matrices=False)
    return dict(pp_mean=mean, pp_scale=scale, components=vt[:min(16, len(x) - 1, x.shape[1])])


def _np_transform(prep, x):
    return ((np.asarray(x, dtype=np.float64) - prep['pp_mean']) / prep['pp_scale']) @ prep['components'].T


def _gpu_prep_fit(x, torch):
    mean, scale = x.mean(0), x.std(0, correction=0)
    scale = torch.where(scale < 1e-12, torch.ones_like(scale), scale)
    _, _, vh = torch.linalg.svd((x - mean) / scale, full_matrices=False)
    return dict(pp_mean=mean, pp_scale=scale, components=vh[:min(16, len(x) - 1, x.shape[1])])


def _gpu_transform(prep, x):
    return ((x - prep['pp_mean']) / prep['pp_scale']) @ prep['components'].T


def _ridge_fit(z, y, alpha, torch):
    mean, intercept = z.mean(0), y.mean(0)
    u, s, vh = torch.linalg.svd(z - mean, full_matrices=False)
    w = vh.T @ ((s / (s.square() + alpha))[:, None] * (u.T @ (y - intercept)))
    return dict(mean=mean, intercept=intercept, weight=w)


def _ridge_score(head, z):
    return (z - head['mean']) @ head['weight'] + head['intercept']


def _numpy_dict(d):
    return {k: v.detach().cpu().numpy().copy() if hasattr(v, 'detach') else np.asarray(v) for k, v in d.items()}


def _pad16(z):
    return np.pad(np.asarray(z, dtype=np.float32), ((0, 0), (0, 16 - z.shape[1])))


def _mlp_train(z, y, init, wd, epochs, z_eval, k, device):
    torch = _torch(device)
    from torch import nn
    torch.manual_seed(int(init))
    net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, k)).to(device)
    xx = torch.from_numpy(_pad16(z)).to(device)
    yy = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
    xe = torch.from_numpy(_pad16(z_eval)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=float(wd), foreach=False, fused=False)
    checkpoints = set(int(e) for e in epochs)
    out = {}
    for ep in range(1, max(checkpoints) + 1):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(xx), yy)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite MLP loss')
        loss.backward()
        opt.step()
        if ep in checkpoints:
            with torch.inference_mode():
                pred = net(xe).cpu().numpy().copy()
            out[ep] = dict(scores=pred, params=_numpy_dict(net.state_dict()), train_loss=float(loss.detach()))
    return out


def predict(head_path, x, device=None):
    """Replay a standalone head. Return N×K fp64 ridge outputs / fp32 MLP logits."""
    with np.load(head_path, allow_pickle=False) as data:
        h = {key: data[key] for key in data.files}
    if device is None:
        device = str(h['device'])
    torch = _torch(device)
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[:, int(h['idx'])]
    if x.ndim != 2 or x.shape[1] != len(h['pp_mean']) or not np.isfinite(x).all():
        raise ValueError('Feature shape/dtype does not match saved head')
    if str(h['head_kind']) == 'ridge':
        with torch.inference_mode():
            prep = {n: torch.as_tensor(h[n], device=device) for n in ('pp_mean', 'pp_scale', 'components')}
            z = _gpu_transform(prep, torch.as_tensor(np.asarray(x, dtype=np.float64), device=device))
            head = {n: torch.as_tensor(h[n], device=device) for n in ('mean', 'intercept', 'weight')}
            return _ridge_score(head, z).cpu().numpy()
    from torch import nn
    z = _np_transform(h, x)
    net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, int(h['K']))).to(device)
    net.load_state_dict({n: torch.from_numpy(h[n]).to(device) for n in ('0.weight', '0.bias', '2.weight', '2.bias')})
    net.eval()
    with torch.inference_mode():
        return net(torch.from_numpy(_pad16(z)).to(device)).cpu().numpy()


def run(x, rows, axis, out, model, device='cuda', seeds=SEEDS, *, readers=('ridge', 'mlp'),
        alphas=ALPHAS, wds=WDS, epochs=EPOCHS, verify=True):
    """Fit every requested layer/split, refit selected configs, and lock common layers.

    Non-default grids/seeds are explicit smoke-test options and recorded in JSON.
    No cached result is trusted: every invocation computes and verifies its heads.
    """
    torch = _torch(device)
    x = np.asarray(x)
    axis, rows, seeds = list(axis), list(rows), tuple(int(s) for s in seeds)
    if x.ndim != 3 or x.shape[:2] != (len(rows), len(axis)) or not np.isfinite(x).all():
        raise ValueError(f'Expected finite N×L×D features, got {x.shape}')
    if not axis or not seeds or len(set(axis)) != len(axis) or len(set(seeds)) != len(seeds):
        raise ValueError('Nonempty, unique layers/seeds required')
    if not set(readers) <= {'ridge', 'mlp'} or not readers:
        raise ValueError(readers)
    if not alphas or min(alphas) <= 0 or not wds or min(wds) < 0 or not epochs or min(epochs) < 1:
        raise ValueError('Invalid hyperparameter grid')
    layer = [layer_number(a) for a in axis]
    y, classes, actual = labels(rows)
    k = len(classes)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'HEADS_VERIFIED').unlink(missing_ok=True)
    result = dict(model=model, K=k, classes=classes, class_indices=actual, seeds=list(seeds), axis=axis, layer=layer,
                  n_samples=len(rows), device=str(device), protocol='D8: train-only preprocessing/grid; train+val refit; validation-only common layer',
                  grid=dict(alphas=list(alphas), wds=list(wds), epochs=list(epochs)), readers={}, heads_verified=False)
    for reader in readers:
        result['readers'][reader] = dict(splits={})
    for seed in seeds:
        tr, va, te, split = split_masks(rows, seed, y)
        dev = tr | va
        for reader in readers:
            records = []
            for idx in range(len(axis)):
                started = time.monotonic()
                print(json.dumps(dict(stage='classification_fit', model=model, reader=reader, seed=seed, idx=idx, layer=layer[idx])), flush=True)
                xx = x[:, idx]
                init = seed + idx + 1
                if reader == 'ridge':
                    with torch.inference_mode():
                        xt = torch.as_tensor(np.asarray(xx, dtype=np.float64), device=device)
                        yt = torch.as_tensor(np.eye(k)[y], device=device)
                        ti = torch.as_tensor(np.flatnonzero(tr), device=device)
                        di = torch.as_tensor(np.flatnonzero(dev), device=device)
                        vi = torch.as_tensor(np.flatnonzero(va), device=device)
                        prep = _gpu_prep_fit(xt[ti], torch)
                        z = _gpu_transform(prep, xt)
                        grid, valid_scores = [], {}
                        for alpha in alphas:
                            head = _ridge_fit(z[ti], yt[ti], alpha, torch)
                            pv = _ridge_score(head, z[vi]).cpu().numpy()
                            metric = _metric(y[va], pv, k, reader)
                            grid.append(dict(alpha=float(alpha), val_balanced_accuracy=metric['balanced_accuracy'], val_loss=metric['loss']))
                            valid_scores[float(alpha)] = pv
                        best = min(grid, key=lambda g: (-g['val_balanced_accuracy'], g['val_loss'], -g['alpha']))
                        val_scores = valid_scores[best['alpha']]
                        ref_prep = _gpu_prep_fit(xt[di], torch)
                        rz = _gpu_transform(ref_prep, xt)
                        head = _ridge_fit(rz[di], yt[di], best['alpha'], torch)
                        scores = _ridge_score(head, rz).cpu().numpy()
                        saved = _numpy_dict(dict(**ref_prep, **head))
                    config = dict(alpha=best['alpha'])
                else:
                    prep, ref_prep = _np_prep_fit(xx[tr]), _np_prep_fit(xx[dev])
                    z, rz = _np_transform(prep, xx), _np_transform(ref_prep, xx)
                    grid, valid_scores = [], {}
                    for wd in wds:
                        fit = _mlp_train(z[tr], y[tr], init, wd, epochs, z[va], k, device)
                        for ep in epochs:
                            pv = fit[int(ep)]['scores']
                            metric = _metric(y[va], pv, k, reader)
                            grid.append(dict(wd=float(wd), epochs=int(ep), val_balanced_accuracy=metric['balanced_accuracy'], val_loss=metric['loss']))
                            valid_scores[(float(wd), int(ep))] = pv
                    best = min(grid, key=lambda g: (-g['val_balanced_accuracy'], g['val_loss'], g['epochs'], -g['wd']))
                    val_scores = valid_scores[(best['wd'], best['epochs'])]
                    ref = _mlp_train(rz[dev], y[dev], init, best['wd'], [best['epochs']], rz, k, device)[best['epochs']]
                    scores = ref['scores']
                    saved = dict(**ref_prep, **ref['params'])
                    config = dict(wd=best['wd'], epochs=best['epochs'], init_seed=init)
                if not np.isfinite(scores).all():
                    raise FloatingPointError(f'{reader} nonfinite scores')
                hd = out / 'heads' / reader / f'seed_{seed}'
                pd = out / 'predictions' / reader / f'seed_{seed}'
                hd.mkdir(parents=True, exist_ok=True)
                pd.mkdir(parents=True, exist_ok=True)
                hp, pp = hd / f'layer_{idx:03d}.npz', pd / f'layer_{idx:03d}.npz'
                np.savez_compressed(hp, **saved, head_kind=reader, K=k, classes=np.array(classes), class_indices=np.array(actual),
                                    device=str(device), seed=seed, idx=idx, layer=layer[idx], axis=axis[idx], **config)
                if verify and not np.array_equal(predict(hp, xx, device=device), scores):
                    raise AssertionError(f'Head replay not bit-identical: {hp}')
                pred = scores.argmax(1)
                vm, tm = _metric(y[va], val_scores, k, reader), _metric(y[te], scores[te], k, reader)
                np.savez_compressed(pp, scores=scores, prediction=pred, truth=y, split=split, val_scores=val_scores,
                                    val_indices=np.flatnonzero(va), episode_id=np.array([str(r.get('episode_id', i)) for i, r in enumerate(rows)]),
                                    test_confusion_matrix=np.array(tm['confusion_matrix']), val_confusion_matrix=np.array(vm['confusion_matrix']))
                records.append(dict(idx=idx, layer=layer[idx], axis=axis[idx], val_balanced_accuracy=vm['balanced_accuracy'],
                                    val_loss=vm['loss'], test_balanced_accuracy=tm['balanced_accuracy'], test_loss=tm['loss'],
                                    val_confusion_matrix=vm['confusion_matrix'], test_confusion_matrix=tm['confusion_matrix'],
                                    head_path=str(hp), prediction_path=str(pp), grid=grid, **config))
                print(json.dumps(dict(stage='classification_layer_done', model=model, reader=reader, seed=seed, idx=idx,
                                      val_balanced_accuracy=vm['balanced_accuracy'], test_balanced_accuracy=tm['balanced_accuracy'],
                                      elapsed_seconds=round(time.monotonic() - started, 3))), flush=True)
            selected = min(records, key=lambda r: (-r['val_balanced_accuracy'], r['val_loss'], r['layer'], r['idx']))
            result['readers'][reader]['splits'][str(seed)] = dict(layers=records, selected_idx=selected['idx'],
                                                                train_samples=int(tr.sum()), val_samples=int(va.sum()), test_samples=int(te.sum()))
    for reader, rd in result['readers'].items():
        rr = [rd['splits'][str(s)]['layers'] for s in seeds]
        means = [(float(np.mean([r[i]['val_balanced_accuracy'] for r in rr])), float(np.mean([r[i]['val_loss'] for r in rr]))) for i in range(len(axis))]
        ci = min(range(len(axis)), key=lambda i: (-means[i][0], means[i][1], layer[i], i))
        rd.update(common_idx=ci, common_layer=layer[ci], common_axis=axis[ci], mean_val_balanced_accuracy=means[ci][0],
                  mean_val_loss=means[ci][1], test_balanced_accuracy=[r[ci]['test_balanced_accuracy'] for r in rr],
                  mean_test_balanced_accuracy=float(np.mean([r[ci]['test_balanced_accuracy'] for r in rr])),
                  confusion_matrix=np.sum([r[ci]['test_confusion_matrix'] for r in rr], axis=0).tolist())
    result['heads_verified'] = bool(verify)
    _dump(out / f'layerwise_{model}.json', result)
    if verify:
        (out / 'HEADS_VERIFIED').write_text('Every layer/split head replay is bit-identical to refit predictions.\n')
    return result


def _cpu_ridge(x, y, tr, va, te, k, alphas):
    """Independent NumPy CPU reference: own preprocessing/SVD and ridge equation."""
    def fit_prep(a):
        mean = np.mean(a, axis=0)
        std = np.std(a, axis=0)
        std[std < 1e-12] = 1.
        _, _, vt = np.linalg.svd((a - mean) / std, full_matrices=False)
        return mean, std, vt[:min(16, len(a) - 1, a.shape[1])]
    def transform(a, p):
        return ((a - p[0]) / p[1]) @ p[2].T
    def fit(z, target, alpha):
        m, b = np.mean(z, axis=0), np.mean(target, axis=0)
        u, s, vt = np.linalg.svd(z - m, full_matrices=False)
        w = vt.T @ ((s / (s * s + alpha))[:, None] * (u.T @ (target - b)))
        return m, b, w
    def score(h, z):
        return (z - h[0]) @ h[2] + h[1]
    x = np.asarray(x, dtype=np.float64)
    target = np.eye(k)[y]
    z = transform(x, fit_prep(x[tr]))
    grid = []
    for alpha in alphas:
        pv = score(fit(z[tr], target[tr], alpha), z[va])
        cm = np.zeros((k, k), dtype=int)
        np.add.at(cm, (y[va], pv.argmax(1)), 1)
        ba = float(np.mean(np.diag(cm) / cm.sum(1)))
        mse = float(np.mean((pv - target[va]) ** 2))
        grid.append((float(alpha), ba, mse))
    best = min(grid, key=lambda a: (-a[1], a[2], -a[0]))
    dev = tr | va
    rz = transform(x, fit_prep(x[dev]))
    scores = score(fit(rz[dev], target[dev], best[0]), rz)
    return best, scores


def classification_anchor(x, rows, axis, out, device='cuda', *, existing_run=None, **run_kwargs):
    """Full-layer/split ridge CPU alignment, MLP repeated fits and head replay.

    ``rows`` may already carry material labels; otherwise friction (or mu) is
    converted to four sorted classes. existing_run accepts a run() result dict or
    its JSON path and reuses its complete grid/refitted heads. Raises on any failed check; the orchestrator
    owns ANCHOR_FAIL/ANCHOR_OK. Writes classification_anchor.json evidence.
    """
    rows = [dict(r) for r in rows]
    if not all('material_idx' in r for r in rows):
        values = [float(r['friction'] if 'friction' in r else r['mu']) for r in rows]
        levels = sorted(set(values))
        if len(levels) != 4:
            raise ValueError(f'Friction anchor requires 4 classes, got {levels}')
        for r, v in zip(rows, values):
            r.update(material_idx=levels.index(v), material=f'mu={v:g}')
    out = Path(out).resolve()
    if existing_run is None:
        result = run(x, rows, axis, out, 'classification_anchor', device=device, **run_kwargs)
        layerwise_path = out / 'layerwise_classification_anchor.json'
    else:
        if run_kwargs:
            raise ValueError('existing_run cannot be combined with fitting options')
        if isinstance(existing_run, (str, Path)):
            layerwise_path = Path(existing_run).resolve()
            result = json.loads(layerwise_path.read_text())
        else:
            result = existing_run
            layerwise_path = Path(next(iter(result['readers'].values()))['splits'][str(result['seeds'][0])]['layers'][0]['head_path']).parents[3] / f"layerwise_{result['model']}.json"
        if list(result['axis']) != list(axis) or result['n_samples'] != len(rows):
            raise ValueError('Existing run feature axes/sample count do not match')
        if set(result['readers']) != {'ridge', 'mlp'}:
            raise ValueError('Complete anchor requires both ridge and mlp')
    y, _, actual = labels(rows)
    k = result['K']
    if k != len(actual) or list(result['class_indices']) != actual:
        raise ValueError('Existing run class mapping does not match')
    out.mkdir(parents=True, exist_ok=True)
    checks, failures = [], []
    for seed in result['seeds']:
        tr, va, te, _ = split_masks(rows, seed, y)
        for reader, rd in result['readers'].items():
            for rec in rd['splits'][str(seed)]['layers']:
                idx = rec['idx']
                with np.load(rec['prediction_path']) as dd:
                    scores, val_scores = dd['scores'], dd['val_scores']
                    if not np.array_equal(dd['truth'], y) or not np.array_equal(dd['split'], split_masks(rows, seed, y)[3]):
                        raise ValueError('Existing run labels/splits differ from anchor rows')
                replay = predict(rec['head_path'], np.asarray(x)[:, idx], device=device)
                check = dict(reader=reader, seed=seed, idx=idx, layer=rec['layer'], replay_bitwise=bool(np.array_equal(scores, replay)))
                if reader == 'ridge':
                    best, cpu = _cpu_ridge(np.asarray(x)[:, idx], y, tr, va, te, k, result['grid']['alphas'])
                    cpu_ba = balanced_accuracy(y[te], cpu[te].argmax(1), k)
                    check.update(cpu_alpha=best[0], gpu_alpha=rec['alpha'], alpha_identical=bool(best[0] == rec['alpha']),
                                 predictions_identical=bool(np.array_equal(cpu[te].argmax(1), scores[te].argmax(1))),
                                 all_predictions_identical=bool(np.array_equal(cpu.argmax(1), scores.argmax(1))),
                                 balanced_accuracy_difference=abs(cpu_ba - rec['test_balanced_accuracy']),
                                 max_score_difference=float(np.max(np.abs(cpu - scores))))
                    passed = (check['all_predictions_identical'] and check['alpha_identical']
                              and check['balanced_accuracy_difference'] <= 1e-6
                              and check['max_score_difference'] <= 1e-6)
                else:
                    xx = np.asarray(x)[:, idx]
                    dev = tr | va
                    prep, rp = _np_prep_fit(xx[tr]), _np_prep_fit(xx[dev])
                    z, rz = _np_transform(prep, xx), _np_transform(rp, xx)
                    args = (rec['init_seed'], rec['wd'], [rec['epochs']])
                    repeat_val = _mlp_train(z[tr], y[tr], *args, z[va], k, device)[rec['epochs']]['scores']
                    repeat = _mlp_train(rz[dev], y[dev], *args, rz, k, device)[rec['epochs']]['scores']
                    check.update(repeat_validation_bitwise=bool(np.array_equal(val_scores, repeat_val)),
                                 repeat_refit_bitwise=bool(np.array_equal(scores, repeat)))
                    passed = check['repeat_validation_bitwise'] and check['repeat_refit_bitwise']
                check['ok'] = bool(passed and check['replay_bitwise'])
                if not check['ok']:
                    failures.append(check)
                checks.append(check)
                print(json.dumps(dict(stage='classification_anchor_check', **check)), flush=True)
    evidence = dict(ok=not failures, model=result['model'], K=k, seeds=result['seeds'], n_layers=len(axis), checks=checks,
                    max_balanced_accuracy_difference=max((c.get('balanced_accuracy_difference', 0.) for c in checks), default=0.),
                    max_score_difference=max((c.get('max_score_difference', 0.) for c in checks), default=0.),
                    failures=failures, layerwise_path=str(layerwise_path))
    _dump(out / 'classification_anchor.json', evidence)
    if failures:
        raise AssertionError(f'Classification anchor failed: {failures[:3]}')
    return evidence
