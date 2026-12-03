#!/usr/bin/env python3
"""Frozen SSv2 probes. Selection is train/dev only; test is a guarded final pass."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np
import torch
from torch import nn
from features import FeatureStore, read_splits
from heads import MomentMLP, QueryAttention
from numerics import LogisticModel, auroc, evaluate, youden_threshold

ROOT = Path(__file__).resolve().parents[2]
ROWS = (
    'dinov3_vitl16_frame', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'vggt_1b_frame',
    'ltx25_22b', 'cosmos25_2b_post', 'wow_1p3b_mask0', 'vjepa21_vitG',
)
C_GRID = (1e-3, 1e-2, 1e-1, 1., 10.)


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_torch(path, data):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def write_curve(path, curve):
    fields = list(dict.fromkeys(k for row in curve for k in row))
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(curve)
    os.replace(tmp, path)


def update_summary(results_root):
    """Summarize held-out metrics for the paper models and additional supported rows."""
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    with (results_root / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ['# SSv2 collision probes', '', 'Rule-based weak labels; each cell is test AUROC / balanced accuracy / F1. - means not finished.', '',
                 '| Row | R0 | R1 | R3 |', '|---|---|---|---|']
        for row in ROWS:
            cells = []
            for head in ('R0', 'R1', 'R3'):
                p = results_root / row / f'{head}.json'
                if p.exists():
                    result = json.loads(p.read_text())
                    m = result.get('test', {}).get('ensemble', {})
                    vals = [m.get(k) for k in ('auroc', 'balanced_accuracy', 'f1')]
                    cells.append(' / '.join('NA' if v is None else f'{v:.4f}' for v in vals))
                else: cells.append('—')
            lines.append('| ' + ' | '.join((row, *cells)) + ' |')
        tmp = results_root / f'.summary.{os.getpid()}.tmp'
        tmp.write_text('\n'.join(lines) + '\n')
        os.replace(tmp, results_root / 'summary.md')


def labels(records, split):
    selected = [r for r in records if r['set'] == split]
    return np.array([int(r['y']) for r in selected]), np.array([int(r['class_id']) for r in selected]), [str(r['id']) for r in selected]


def reduce_features(x, head):
    if head == 'R3': return x
    out = []
    for i in range(0, len(x), 64):
        z = torch.from_numpy(np.asarray(x[i:i+64])).float()
        if head == 'R0': a = z.mean(1)
        else: a = torch.cat((z.mean(1), z.amax(1), z.std(1, unbiased=False)), -1)
        out.append(a.numpy())
    return np.concatenate(out)


def load_features(store, layer, sigma, split, head):
    return reduce_features(store.load(layer, sigma, split, 'grid4' if head == 'R3' else 'global'), head)


def make_head(head, dim, steps, queries):
    return MomentMLP(dim) if head == 'R1' else QueryAttention(dim, steps, num_queries=queries)


@torch.no_grad()
def predict(model, x, device, batch_size):
    model.eval()
    output = []
    for i in range(0, len(x), batch_size):
        z = torch.as_tensor(x[i:i+batch_size], dtype=torch.float32, device=device)
        output.append(model(z).sigmoid().double().cpu().numpy())
    return np.concatenate(output)


def fit_neural(head, x, y, devx, devy, dim, steps, queries, seed, args):
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = make_head(head, dim, steps, queries).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best, stale, state, best_probs = -float('inf'), 0, None, None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        loss_sum = 0.
        for i in range(0, len(x), args.batch_size):
            ix = order[i:i+args.batch_size]
            xb = torch.as_tensor(x[ix], dtype=torch.float32, device=args.device)
            yb = torch.as_tensor(y[ix], dtype=torch.float32, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb), yb)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix)
        probs = predict(model, devx, args.device, args.batch_size)
        score = auroc(devy, probs)
        history.append({'epoch': epoch, 'train_bce': loss_sum / len(x), 'dev_auroc': score})
        if score > best + 1e-12:
            best, stale = score, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_probs = probs
            best_epoch = epoch
        else: stale += 1
        if stale >= args.patience: break
    return state, best_probs, {'seed': seed, 'best_epoch': best_epoch, 'epochs_run': epoch,
                                'dev_auroc': best, 'history': history}


def nearest_layers(best, count):
    return sorted(sorted(range(count), key=lambda x: (abs(x-best), x))[:3])


def fingerprint(args, records, store):
    inputs = []
    for r in records:
        if r['set'] == 'test': continue
        p = args.feature_dir / f"{r['id']}.npz"
        st = p.stat()
        inputs.append((str(r['id']), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino))
    config = {'records': records, 'inputs': inputs, 'feature_dir': str(args.feature_dir.resolve()),
              'protocol_hash': store.metadata.get('protocol_hash'), 'shape': store.shape,
              'epochs': args.epochs, 'patience': args.patience, 'seeds': args.seeds,
              'batch_size': args.batch_size, 'C_grid': C_GRID, 'n_boot': args.n_boot,
              'bootstrap_seed': args.bootstrap_seed,
              'code_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in Path(__file__).parent.glob('*.py')}}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def select_r0(store, records, args):
    y, _, _ = labels(records, 'train')
    dy, _, _ = labels(records, 'dev')
    curve, best = [], -float('inf')
    selected = None
    for layer in range(store.shape[0]):
        for sigma in range(store.shape[1]):
            x = load_features(store, layer, sigma, 'train', 'R0')
            dx = load_features(store, layer, sigma, 'dev', 'R0')
            for C in C_GRID:
                model = LogisticModel(C, device=args.device).fit(x, y)
                if not model.solver_info_.get('converged'):
                    raise RuntimeError(f'R0 solver did not converge: {model.solver_info_}')
                probs = model.predict_proba(dx)
                score = auroc(dy, probs)
                curve.append({'layer': layer, 'sigma': sigma, 'C': C, 'dev_auroc': score})
                if score > best + 1e-12:
                    best = score
                    selected = {'layer': layer, 'sigma': sigma, 'C': C,
                                'states': [model.state_dict()], 'dev_probs': [probs],
                                'training': [dict(model.solver_info_)]}
            print(f'R0 layer={layer} sigma={sigma} best_dev={best:.6f}', flush=True)
            del x, dx
    return selected, curve


def select_neural(head, store, records, r0, args):
    y, _, _ = labels(records, 'train')
    dy, _, _ = labels(records, 'dev')
    layers = nearest_layers(r0['layer'], store.shape[0])
    sigma = r0['sigma']
    curve, best, selected = [], -float('inf'), None
    for layer in layers:
        x = load_features(store, layer, sigma, 'train', head)
        dx = load_features(store, layer, sigma, 'dev', head)
        for queries in ((1, 4) if head == 'R3' else (1,)):
            states, probs, training = [], [], []
            for seed in args.seeds:
                state, p, info = fit_neural(head, x, y, dx, dy, store.shape[3], store.shape[2], queries, seed, args)
                states.append(state); probs.append(p); training.append(info)
                curve.append({'layer': layer, 'sigma': sigma, 'num_queries': queries, 'seed': seed,
                              'dev_auroc': info['dev_auroc'], 'best_epoch': info['best_epoch']})
            score = float(np.mean([t['dev_auroc'] for t in training]))
            curve.append({'layer': layer, 'sigma': sigma, 'num_queries': queries, 'seed': 'mean',
                          'dev_auroc': score, 'best_epoch': ''})
            if score > best + 1e-12:
                best = score
                selected = {'layer': layer, 'sigma': sigma, 'num_queries': queries,
                            'states': states, 'dev_probs': probs, 'training': training,
                            'candidate_layers': layers, 'selection_mean_seed_auroc': score}
            print(f'{head} layer={layer} sigma={sigma} queries={queries} mean_dev={score:.6f}', flush=True)
        del x, dx
    return selected, curve


def evaluate_set(records, split, probs, thresholds, args):
    y, classes, ids = labels(records, split)
    ensemble = np.mean(probs, axis=0)
    result = {'ids': ids, 'y': y, 'class_id': classes,
              'ensemble': evaluate(y, ensemble, classes, thresholds[-1], device=args.device,
                                   n_boot=args.n_boot, seed=args.bootstrap_seed),
              'ensemble_probabilities': ensemble, 'threshold': thresholds[-1], 'seeds': []}
    for i, p in enumerate(probs):
        result['seeds'].append({'seed': None if args.head == 'R0' else args.seeds[i],
                                'threshold': thresholds[i], 'probabilities': p,
                                'metrics': evaluate(y, p, classes, thresholds[i], device=args.device,
                                                    n_boot=args.n_boot, seed=args.bootstrap_seed)})
    return result


def validate_released_selection(selected, metadata, store, args):
    """Check a released head against regenerated features and saved thresholds."""
    if metadata.get('row') != args.row or metadata.get('head') != args.head:
        raise ValueError('Released selection model/head differs from requested row/head')
    if store.metadata.get('row') != args.row:
        raise ValueError('Feature metadata row differs from requested model')
    if tuple(metadata['feature_shape']) != tuple(store.shape):
        raise ValueError('Feature shape differs from released selection')
    for key in ('layer', 'sigma', 'num_queries', 'C'):
        if key in metadata['selection'] and selected.get(key) != metadata['selection'][key]:
            raise ValueError(f'Checkpoint/selection JSON mismatch: {key}')
    if not 0 <= selected['layer'] < store.shape[0] or not 0 <= selected['sigma'] < store.shape[1]:
        raise ValueError('Selected layer/sigma is outside regenerated feature dimensions')
    expected = 1 if args.head == 'R0' else len(args.seeds)
    if len(selected['states']) != expected:
        raise ValueError('Released weight count differs from requested seed count')
    if args.head != 'R0' and metadata['configuration']['seeds'] != list(args.seeds):
        raise ValueError('Requested seeds differ from released seed order')
    if args.head == 'R0':
        state = selected['states'][0]
        dim = store.shape[3]
        if any(np.asarray(state[k]).shape != (dim,) for k in ('scaler_mean', 'scaler_scale')):
            raise ValueError('Released scaler dimension differs from feature dimension')
        if np.asarray(state['coef']).shape != (1, dim):
            raise ValueError('Released logistic coefficient dimension differs from features')
    thresholds = list(metadata['thresholds']['per_seed']) + [metadata['thresholds']['ensemble']]
    if len(thresholds) != expected + 1 or not np.isfinite(np.asarray(thresholds, dtype=float)).all():
        raise ValueError('Released thresholds must be finite and match the weight count')
    return thresholds


def reuse_selected_head(args, records, store):
    """Regenerate predictions from released weights and their fixed dev thresholds."""
    source = args.selected_root / args.row
    metadata = json.loads((source / f'{args.head}_selection.json').read_text())
    saved = torch.load(source / f'{args.head}_selection.pt', map_location='cpu', weights_only=False)
    selected = saved['selected']
    thresholds = validate_released_selection(selected, metadata, store, args)
    outdir = args.results_root / args.row
    suffix = '_reused_dev_only' if args.dev_only else '_reused'
    output = outdir / f'{args.head}{suffix}.json'
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a new results root')
    result = {'row': args.row, 'head': args.head, 'mode': 'reuse_selected',
              'selection': metadata['selection'], 'thresholds': metadata['thresholds'],
              'threshold_source': 'released development-set thresholds',
              'feature_shape': store.shape}
    for split in (('dev',) if args.dev_only else ('dev', 'test')):
        store.allow_test = split == 'test'
        try:
            x = load_features(store, selected['layer'], selected['sigma'], split, args.head)
            probabilities = []
            for state in selected['states']:
                if args.head == 'R0':
                    model = LogisticModel.from_state_dict(state, device=args.device)
                    probabilities.append(model.predict_proba(x))
                else:
                    model = make_head(args.head, store.shape[3], store.shape[2], selected['num_queries']).to(args.device)
                    model.load_state_dict(state, strict=True)
                    probabilities.append(predict(model, x, args.device, args.batch_size))
            result[split] = evaluate_set(records, split, probabilities, thresholds, args)
            del x
        finally:
            store.allow_test = False
    atomic_json(output, result)
    print(f'Wrote {output}', flush=True)


def run_head(args, records, store, signature):
    head = args.head
    access_start = len(store.load_log)
    outdir = args.results_root / args.row
    prefix = head + ('_dev_only' if args.dev_only else '')
    final_path = outdir / f'{prefix}.json'
    selection_path = outdir / f'{prefix}_selection.pt'
    marker = outdir / f'{head}_test_started.json'
    with (outdir / f'.{head}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final_path.exists():
            existing = json.loads(final_path.read_text())
            if existing.get('signature') != signature:
                raise RuntimeError(f'{final_path} exists with different inputs/config; use a separate results root')
            print(f'Already complete: {final_path}', flush=True)
            return
        if not args.dev_only and marker.exists():
            raise RuntimeError(f'{marker}: test was already opened; refusing automatic reevaluation')
        if selection_path.exists():
            saved = torch.load(selection_path, map_location='cpu', weights_only=False)
            if saved['signature'] != signature: raise RuntimeError('Stale selection checkpoint; use separate results root')
            selected, curve = saved['selected'], saved['curve']
        else:
            if head == 'R0': selected, curve = select_r0(store, records, args)
            else:
                r0prefix = 'R0_dev_only' if args.dev_only else 'R0'
                r0path = outdir / f'{r0prefix}_selection.pt'
                if not r0path.exists(): raise RuntimeError('Run R0 first with identical inputs/config')
                r0 = torch.load(r0path, map_location='cpu', weights_only=False)
                if r0['signature'] != signature: raise RuntimeError('R0 selection signature mismatch')
                selected, curve = select_neural(head, store, records, r0['selected'], args)
            atomic_torch(selection_path, {'signature': signature, 'selected': selected, 'curve': curve})
        write_curve(outdir / f'{prefix}_layer_curve.csv', curve)
        dy, _, _ = labels(records, 'dev')
        thresholds = [youden_threshold(dy, p) for p in selected['dev_probs']]
        thresholds.append(youden_threshold(dy, np.mean(selected['dev_probs'], axis=0)))
        result = {'row': args.row, 'head': head, 'signature': signature, 'dev_only': args.dev_only,
                  'label_note': 'rule-based weak labels; not manually verified collision ground truth', 'feature_shape': store.shape,
                  'feature_meta': store.metadata, 'layer_indices': 'zero_based',
                  'selection': {k: v for k, v in selected.items() if k not in ('states', 'dev_probs', 'training')},
                  'training': selected['training'], 'layer_curve': curve,
                  'thresholds': {'per_seed': thresholds[:-1], 'ensemble': thresholds[-1]},
                  'configuration': {'optimizer': 'AdamW', 'lr': 1e-3, 'weight_decay': 1e-2,
                    'dropout': .2 if head == 'R1' else 0., 'max_epochs': args.epochs, 'patience': args.patience,
                    'seeds': args.seeds if head != 'R0' else [], 'batch_size': args.batch_size,
                    'bootstrap_reps': args.n_boot, 'bootstrap_seed': args.bootstrap_seed,
                    'selection_rule': 'dev AUROC; neural mean across seeds; ties first layer/query/C',
                    'attention_dim': 256, 'std_correction': 0},
                  'dev': evaluate_set(records, 'dev', selected['dev_probs'], thresholds, args)}
        if head == 'R0':
            result['configuration'] = {
                'solver': 'newton-cholesky-fp64', 'C_grid': C_GRID,
                'standardization': 'train-only StandardScaler, population variance',
                'bootstrap_reps': args.n_boot, 'bootstrap_seed': args.bootstrap_seed,
                'selection_rule': 'dev AUROC; ties first layer/sigma/smallest C'}
        result['selection_feature_access_log'] = store.load_log[access_start:].copy()
        atomic_json(outdir / f'{prefix}_selection.json', {k: v for k, v in result.items() if k != 'dev'})
        if not args.dev_only:
            if not labels(records, 'test')[2]: raise ValueError('Final evaluation requires test records')
            atomic_json(marker, {'head': head, 'signature': signature, 'pid': os.getpid(), 'time': time.time()})
            store.allow_test = True
            tx = load_features(store, selected['layer'], selected['sigma'], 'test', head)
            probabilities = []
            for state in selected['states']:
                if head == 'R0':
                    model = LogisticModel.from_state_dict(state, device=args.device)
                    probabilities.append(model.predict_proba(tx))
                else:
                    model = make_head(head, store.shape[3], store.shape[2], selected['num_queries']).to(args.device)
                    model.load_state_dict(state)
                    probabilities.append(predict(model, tx, args.device, args.batch_size))
            result['test'] = evaluate_set(records, 'test', probabilities, thresholds, args)
            del tx
            store.allow_test = False
        result['feature_access_log'] = store.load_log[access_start:]
        atomic_json(final_path, result)
        if not args.dev_only and not args.no_summary: update_summary(args.results_root)
        print(f'Wrote {final_path}', flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--row', required=True)
    p.add_argument('--head', required=True, choices=('R0', 'R1', 'R3'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--feature-dir', type=Path)
    p.add_argument('--splits', type=Path, default=ROOT / 'data/splits.csv')
    p.add_argument('--results-root', type=Path, default=ROOT / 'results')
    p.add_argument('--dev-only', action='store_true', help='Never open test feature files; separate output names')
    p.add_argument('--available-only', action='store_true', help='Dev-only dry run on available train/dev files')
    p.add_argument('--run-remaining', action='store_true', help='Run this head and subsequent heads in R0,R1,R3 order')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seeds', type=int, nargs=3, default=[20261015, 20261016, 20261017])
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--bootstrap-seed', type=int, default=20261018)
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--no-summary', action='store_true', help='Leave the audited summary to its dedicated generator')
    p.add_argument('--reuse-selected', action='store_true', help='Evaluate released heads with saved thresholds on regenerated features')
    p.add_argument('--selected-root', type=Path, help='Installed readouts/events_physion_depth/ssv2 directory')
    a = p.parse_args(argv)
    if not 1 <= a.epochs <= 200 or a.patience < 1 or a.batch_size < 1 or a.n_boot < 1:
        p.error('epochs must be 1..200; patience/batch-size/n-boot positive')
    if a.available_only and not a.dev_only: p.error('--available-only requires --dev-only')
    if a.reuse_selected and a.selected_root is None: p.error('--reuse-selected requires --selected-root')
    if a.selected_root is not None and not a.reuse_selected: p.error('--selected-root requires --reuse-selected')
    if a.reuse_selected and a.available_only: p.error('--reuse-selected requires the complete evaluation split')
    if len(set(a.seeds)) != 3: p.error('Use three distinct seeds')
    if Path(a.row).name != a.row or a.row in ('.', '..'): p.error('row must be a filename component')
    a.feature_dir = a.feature_dir or ROOT / 'features' / a.row
    return a


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    records = read_splits(args.splits)
    if args.available_only:
        records = [r for r in records if r['set'] != 'test' and (args.feature_dir / f"{r['id']}.npz").exists()]
    required = [r for r in records if not args.dev_only or r['set'] != 'test']
    missing = [r['id'] for r in required if not (args.feature_dir / f"{r['id']}.npz").is_file()]
    if missing: raise FileNotFoundError(f'Missing {len(missing)} required feature files; first ids: {missing[:10]}')
    for split in ('train', 'dev'):
        y, _, ids = labels(records, split)
        if len(np.unique(y)) != 2: raise ValueError(f'{split} needs both classes; found {len(ids)} videos')
    outdir = args.results_root / args.row
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'readout.pid').write_text(str(os.getpid()) + '\n')
    store = FeatureStore(args.feature_dir, outdir / 'cache', records, allow_test=False, use_cache=not args.no_cache)
    signature = None if args.reuse_selected else fingerprint(args, records, store)
    heads = ('R0', 'R1', 'R3')
    for head in heads[heads.index(args.head):] if args.run_remaining else (args.head,):
        args.head = head
        store.allow_test = False
        if args.reuse_selected:
            reuse_selected_head(args, records, store)
        else:
            run_head(args, records, store, signature)


if __name__ == '__main__':
    main()
