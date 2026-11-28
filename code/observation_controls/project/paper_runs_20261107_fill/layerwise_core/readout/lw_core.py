"""an earlier pipeline stage (paper_runs_20261107_fill): generalised copy of an earlier pipeline stage's friction_lw.py (paper_runs_20261106_layerwise/I/readout).
Only changes: TASK / TARGETS / RES / feature root / row source are set by configure() (friction or kinematics, original
manifest or the new-shape subsets), the 128-row assertion is replaced by the row source, README/json texts are generic.
Numerics (ridge, MLP grid, seeds, selection rules) are unchanged.

Original docstring: an earlier pipeline stage: Genesis friction batch, layer-wise ridge + MLP readouts (mean speed `speed_mean`, friction coefficient
`friction` (= labels_genesis_v1.csv column `mu`)).

Protocol = previous round (B's P0-3 pipeline + the original MLP readout):
  * rows = locked manifest, task 'friction' (128 videos, 32 groups); 3 fixed splits 91801/2/3 (train/val/test 64/32/32, groups 16/8/8)
  * feature = ordered_target (target-mask pooled), every transformer block; diffusion rows only at sigma* = t671
  * ridge  = B's GPU fp64 port of readouts.run_feature (standardise -> PCA16 -> ridge, alpha grid 1e-3..1e3 picked on val per
             layer; layer picked on val; refit train+val; test never used for selection), save_all_layer_heads=True
  * mlp_fixed = original temporal_capacity/mlp_readouts.run: per layer Representation(pca16) fit on train (for val) and on
             train+val (refit), 16->128->1 ReLU MLP, AdamW lr 1e-3 wd 0.01, 400 full-batch epochs, init seed = seed+idx+1
  * mlp (main) = same network/optimiser/seed, but weight decay and epochs selected on val per layer:
             wd in {0.01, 0.1, 1.0} x epochs in {100, 200, 400, 800, 1600} (the original config is one grid point; epochs are
             checkpoints of one run, bit-identical to separate runs); refit train+val with the selected config.
  * layer selection for the single-cell table: (a) per seed (previous-round rule) and (b) one common layer per model =
    argmax of the 3-seed mean validation R^2 (reported with its 3-seed mean test R^2).
Layer numbering (`layer`): 1-based transformer block index (blocks.i -> i+1, DINOv3 'L06' -> 6, VGGT 'L6' -> 6 = aggregator
block-pair 6); 0 = VGGT 'enc' (DINOv2 patch-encoder output before the aggregator).  Position index `idx` (0-based, order of
the feature axis) is stored too.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
T = ROOT / 'paper_runs_20261105'
T2 = ROOT / 'paper_runs_20261106_layerwise'
T3 = ROOT / 'paper_runs_20261107_fill'
sys.path.insert(0, str(T / 'base_pipeline/readout'))
import tfeats as TF
from pkgbridge import pkg
from gpu_readout import run_feature_gpu

TF.FROOT = T3 / 'features/orig'
TASK = 'friction'
TARGETS = ['speed_mean', 'friction']
SEEDS = [91801, 91802, 91803]
KEY = 'ordered_target'
RES = T3 / 'results/genesis_shape'
DESC = 'Genesis friction batch (original shape)'
ROWS_FN = None
TARGET_DESC = {'speed_mean': 'mean |v| over the observed frames 0..c-1', 'friction': 'friction coefficient mu (4 levels 0.12/0.2/0.3/0.4)',
               'vx': 'signed mean velocity x over the observed frames 0..c-1 (m/s)', 'vy': 'signed mean velocity y over the observed frames 0..c-1 (m/s)'}


def configure(task, targets, res, froot, desc, rows_fn=None):
    global TASK, TARGETS, RES, DESC, ROWS_FN
    TASK, TARGETS, RES, DESC, ROWS_FN = task, list(targets), Path(res), desc, rows_fn
    TF.FROOT = Path(froot)
WDS = [0.01, 0.1, 1.0]
EPOCHS = [100, 200, 400, 800, 1600]
FIXED = (0.01, 400)

MODELS = {
    'dinov3_vitl16': ('c', 'dinov3_vitl16_frame', None, 24, ['L06', 'L12', 'L18', 'L24']),
    'vjepa21_vitl': ('venc', 'vjepa21_vitl', None, 24, None),
    'qwen3vl_8b_vis': ('venc', 'qwen3vl_8b_vis', None, 27, None),
    'ltx25_22b': ('c', 'ltx25_22b', 't671', 48, None),
    'vggt_1b': ('c', 'vggt_1b_frame', None, 24, ['enc', 'L6', 'L12', 'L18', 'L24']),
    'cosmos25_2b': ('c', 'cosmos25_2b', 't671', 28, None),
    'dinov3_vits16': ('c', 'dinov3_vits16_frame', None, 12, ['L03', 'L06', 'L09', 'L12']),
    'dinov3_vitb16': ('c', 'dinov3_vitb16_frame', None, 12, ['L03', 'L06', 'L09', 'L12']),
    'dinov3_vith16plus': ('c', 'dinov3_vith16plus_frame', None, 32, ['L08', 'L16', 'L24', 'L32']),
    'dinov3_vit7b16': ('c', 'dinov3_vit7b16_frame', None, 40, ['L10', 'L20', 'L30', 'L40']),
    'vjepa21_vitb': ('venc', 'vjepa21_vitb', None, 12, None),
    'vjepa21_vitg': ('venc', 'vjepa21_vitg', None, 40, None),
    'vjepa21_vitG': ('venc', 'vjepa21_vitG', None, 48, None),
}
for _m, (_lay, _d, *_r) in MODELS.items():
    TF.MODELS[_m] = (_lay, _d, 'e0' if _lay == 'c' else 'main', 'e12' if _lay == 'c' else 'main')


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False), flush=True)


def layer_number(name: str) -> int:
    n = name.split('/', 1)[-1]
    if n == 'enc':
        return 0
    m = re.fullmatch(r'blocks\.(\d+)', n)
    if m:
        return int(m.group(1)) + 1
    m = re.fullmatch(r'L(\d+)', n)
    if m:
        return int(m.group(1))
    raise ValueError(name)


def load(model, positions=None):
    lay, d, sigma, nb, _ = MODELS[model]
    rows = ROWS_FN() if ROWS_FN is not None else TF.task_rows(TASK)
    assert len(rows) >= 32 and all(r['task'] == TASK for r in rows)
    x, axis = TF.load(model, TASK, KEY, rows, sigma=sigma)
    if positions is not None:
        keep = [axis.index(p) if p in axis else axis.index(f'{sigma}/{p}') for p in positions]
        x, axis = x[:, keep], [axis[i] for i in keep]
    return rows, x, axis


def ridge(model, rows, x, axis, out_root, seeds=SEEDS):
    out = []
    for seed in seeds:
        out.append(run_feature_gpu(rows, x, TASK, seed, 'pca16', KEY, output_root=out_root, save_all_layer_heads=True))
        d = Path(out_root) / f'{TASK}_{seed}_pca16_{KEY}'
        (d / 'feature_axis.json').write_text(json.dumps(dict(feature_axis=list(axis),
                                                             layer=[layer_number(a) for a in axis]), indent=0))
    return out


def ridge_table(rows, out_root):
    """per target/seed/layer: alpha, val_mse, val_r2 (train fit -> val), test metrics (train+val refit)."""
    R = pkg()['R']
    res = {}
    for seed in SEEDS:
        tr, va, te = R.split_masks(rows, seed)
        d = Path(out_root) / f'{TASK}_{seed}_pca16_{KEY}'
        for target in TARGETS:
            y = R.y_for(rows, target)
            vv = float(np.mean((y[va] - y[va].mean()) ** 2))
            s = json.loads((d / target / 'summary.json').read_text())
            per = []
            for c in s['all_layers']:
                st = c['setting']
                per.append(dict(idx=st['layer'] - 1, alpha=st['alpha'], val_mse=st['val_loss'], val_r2=1 - st['val_loss'] / vv,
                                test_r2=c['test']['r2'], test_mae=c['test']['mae'], test_spearman=c['test']['spearman']))
            res.setdefault(target, {})[seed] = dict(layers=per, selected_idx=s['setting']['layer'] - 1,
                                                    selected_test_r2=s['metrics']['r2'])
    return res


def _train(N, z, y, seed, wd, ckpts, z_eval):
    """= mlp_math.fit_mlp (regression) with AdamW weight_decay=wd, returning predictions on z_eval at every checkpoint
    epoch and the parameters at each checkpoint.  Bit-identical to fit_mlp(seed, epochs=c) for wd=0.01."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    yy = np.asarray(y, dtype='float64')[:, None]
    mean, scale = yy.mean(0), yy.std(0)
    scale[scale < 1e-12] = 1.
    target = torch.from_numpy(((yy - mean) / scale).astype('float32'))
    xx = torch.from_numpy(N.pad16(z))
    xe = torch.from_numpy(N.pad16(z_eval))
    net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=wd)
    out, ck = {}, set(ckpts)
    for ep in range(1, max(ckpts) + 1):
        opt.zero_grad(set_to_none=True)
        p = net(xx)
        loss = ((p - target) ** 2).mean()
        assert torch.isfinite(loss), 'MLP loss non-finite'
        loss.backward()
        opt.step()
        if ep in ck:
            with torch.inference_mode():
                pe = net(xe).numpy().astype('float64') * scale + mean
            out[ep] = dict(pred=pe[:, 0], params={k: v.detach().numpy().copy() for k, v in net.state_dict().items()},
                           label_mean=mean.copy(), label_scale=scale.copy(), loss=float(loss.detach()))
    return out


def mlp(model, rows, x, axis, out_root, targets=None, check_fixed=True, seeds=SEEDS):
    targets = TARGETS if targets is None else targets
    ns = pkg()
    R, M, N = ns['R'], ns['M'], ns['N']
    import torch
    torch.set_num_threads(2)
    groups = np.array([str(r['group']) for r in rows])
    result = {}
    for seed in seeds:
        tr, va, te = R.split_masks(rows, seed)
        dev = tr | va
        sd = Path(out_root) / f'{TASK}_{seed}'
        sd.mkdir(parents=True, exist_ok=True)
        if (sd / 'DONE.json').exists():
            result[seed] = json.loads((sd / 'result.json').read_text())
            continue
        preps = []
        for i in range(x.shape[1]):
            pp = M.Representation().fit(x[tr, i], 'pca16')
            rp = M.Representation().fit(x[dev, i], 'pca16')
            preps.append((pp.transform(x[:, i]), rp, rp.transform(x[:, i])))
        np.savez_compressed(sd / 'layer_preprocessing.npz', pp_mean=np.stack([p[1].mean for p in preps]),
                            pp_scale=np.stack([p[1].scale for p in preps]),
                            components=np.stack([p[1].components for p in preps]),
                            layer=np.array([layer_number(a) for a in axis]), axis=np.array(axis),
                            note='train+val refit preprocessing per layer (numpy Representation pca16), shared by targets')
        result[seed] = {}
        for target in targets:
            y = R.y_for(rows, target)
            vv = float(np.mean((y[va] - y[va].mean()) ** 2))
            per, heads, heads_fixed, preds, preds_fixed = [], [], [], [], []
            for i, (z, rp, rz) in enumerate(preps):
                init = seed + i + 1
                grid = []
                for wd in WDS:
                    o = _train(N, z[tr], y[tr], init, wd, EPOCHS, z[va])
                    for ep in EPOCHS:
                        grid.append(dict(wd=wd, epochs=ep, val_mse=float(np.mean((o[ep]['pred'] - y[va]) ** 2))))
                best = min(grid, key=lambda g: (g['val_mse'], g['epochs'], g['wd']))
                fixed = next(g for g in grid if (g['wd'], g['epochs']) == FIXED)
                eps_needed = sorted({best['epochs']} | ({FIXED[1]} if best['wd'] == FIXED[0] else set()))
                ref = _train(N, rz[dev], y[dev], init, best['wd'], eps_needed, rz)
                hb = ref[best['epochs']]
                hf = ref[FIXED[1]] if best['wd'] == FIXED[0] else _train(N, rz[dev], y[dev], init, FIXED[0], [FIXED[1]], rz)[FIXED[1]]
                if check_fixed and i == 0:
                    h0 = N.fit_mlp(rz[dev], y[dev], seed=init)
                    assert np.array_equal(N.predict(h0, rz), hf['pred']), 'checkpointed trainer != mlp_math.fit_mlp'
                pb, pf = hb['pred'], hf['pred']
                mb = R.metric(y[te], pb[te], target, groups[te])
                mf = R.metric(y[te], pf[te], target, groups[te])
                per.append(dict(idx=i, layer=layer_number(axis[i]), init_seed=init, wd=best['wd'], epochs=best['epochs'],
                                val_mse=best['val_mse'], val_r2=1 - best['val_mse'] / vv, test_r2=mb['r2'], test_mae=mb['mae'],
                                test_spearman=mb['spearman'],
                                fixed=dict(val_mse=fixed['val_mse'], val_r2=1 - fixed['val_mse'] / vv, test_r2=mf['r2'],
                                           test_mae=mf['mae']),
                                grid=grid))
                heads.append(hb)
                heads_fixed.append(hf)
                preds.append(pb)
                preds_fixed.append(pf)
            sel = min(per, key=lambda p: (p['val_mse'], p['idx']))
            self_ = min(per, key=lambda p: (p['fixed']['val_mse'], p['idx']))
            td = sd / target
            td.mkdir(exist_ok=True)
            for nm, hs, ps in (('mlp', heads, preds), ('mlp_fixed', heads_fixed, preds_fixed)):
                np.savez_compressed(td / f'layer_heads_{nm}.npz',
                                    **{k: np.stack([h['params'][k] for h in hs]) for k in hs[0]['params']},
                                    label_mean=np.stack([h['label_mean'] for h in hs]),
                                    label_scale=np.stack([h['label_scale'] for h in hs]),
                                    wd=np.array([p['wd'] if nm == 'mlp' else FIXED[0] for p in per]),
                                    epochs=np.array([p['epochs'] if nm == 'mlp' else FIXED[1] for p in per]),
                                    init_seed=np.array([p['init_seed'] for p in per]),
                                    layer=np.array([p['layer'] for p in per]), axis=np.array(axis))
                np.savez_compressed(td / f'predictions_{nm}.npz', prediction=np.stack(ps), truth=y,
                                    episode_id=np.array([r['episode_id'] for r in rows]), group=groups,
                                    split=np.array([R.split_value(r, seed) for r in rows]),
                                    layer=np.array([p['layer'] for p in per]))
            result[seed][target] = dict(layers=per, selected_idx=sel['idx'], selected_test_r2=sel['test_r2'],
                                        fixed_selected_idx=self_['idx'], fixed_selected_test_r2=self_['fixed']['test_r2'])
            log(model=model, stage='mlp', seed=seed, target=target, sel_layer=sel['layer'], test=round(sel['test_r2'], 4),
                fixed_layer=self_['layer'], fixed_test=round(self_['fixed']['test_r2'], 4))
        (sd / 'result.json').write_text(json.dumps(result[seed]))
        (sd / 'DONE.json').write_text(json.dumps(dict(t=time.strftime('%F %T'), n_layers=len(axis))))
    return result


def old_ridge(model, seed, target):
    sub = 'readouts_sigstar' if MODELS[model][2] else 'readouts'
    p = T / 'results/P0-3/readouts' / model / sub / f'{TASK}_{seed}_pca16_{KEY}' / target
    if not p.exists():
        return None
    s = json.loads((p / 'summary.json').read_text())
    with np.load(p / 'predictions.npz') as d:
        pred = d['prediction'].copy()
    return dict(r2=s['metrics']['r2'], layer=s['setting']['layer'], alpha=s['setting']['alpha'], pred=pred, path=str(p))


OLD_MLP = {
    'dinov3_vitl16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vitl16_frame/mlp',
    'vggt_1b': ROOT / 'dinov3/core/results/genesis_probe/vggt_1b_frame/mlp',
    'cosmos25_2b': ROOT / 'dinov3/core/results/genesis_probe/cosmos25_2b/mlp',
    'ltx25_22b': ROOT / 'dinov3/core/results/genesis_probe/ltx25_22b/mlp',
    'vjepa21_vitl': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitl/main/mlp',
    'qwen3vl_8b_vis': ROOT / 'genesis_controlled_pack/02_结果/Qwen_MLP/Qwen3-VL-8B-Instruct-visual',
    'dinov3_vits16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vits16_frame/mlp',
    'dinov3_vitb16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vitb16_frame/mlp',
    'dinov3_vith16plus': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vith16plus_frame/mlp',
    'dinov3_vit7b16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vit7b16_frame/mlp',
    'vjepa21_vitb': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitb/main/mlp',
    'vjepa21_vitg': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitg/main/mlp',
    'vjepa21_vitG': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitG/main/mlp',
}
OLD_RIDGE_REL = {
    'dinov3_vits16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vits16_frame/readouts',
    'dinov3_vitb16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vitb16_frame/readouts',
    'dinov3_vith16plus': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vith16plus_frame/readouts',
    'dinov3_vit7b16': ROOT / 'dinov3/core/results/genesis_probe/dinov3_vit7b16_frame/readouts',
    'vjepa21_vitb': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitb/main/readouts',
    'vjepa21_vitg': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitg/main/readouts',
    'vjepa21_vitG': ROOT / 'release_video_encoders/code/exp_genesis/readout/results/vjepa21_vitG/main/readouts',
}


def old_mlp(model, seed, target):
    base = OLD_MLP.get(model)
    if base is None:
        return None
    for p in (base / f'{TASK}_{seed}' / target, base / TASK / str(seed) / target):
        if (p / 'summary.json').exists():
            s = json.loads((p / 'summary.json').read_text())
            return dict(r2=s['metrics']['r2'], layer=s['setting']['layer'], path=str(p),
                        all_test=[c['test']['r2'] for c in s.get('all_layers', [])])
    return None


def old_ridge_any(model, seed, target):
    o = old_ridge(model, seed, target)
    if o is not None or model not in OLD_RIDGE_REL:
        return o
    p = OLD_RIDGE_REL[model] / f'{TASK}_{seed}_pca16_{KEY}' / target
    if not (p / 'summary.json').exists():
        return None
    s = json.loads((p / 'summary.json').read_text())
    return dict(r2=s['metrics']['r2'], layer=s['setting']['layer'], alpha=s['setting'].get('alpha'), pred=None, path=str(p))


def anchor(model, out, seeds=SEEDS, report=True):
    """Reproduce the previous round on its candidate layers: ridge (selected test R^2 + predictions) and MLP_fixed."""
    _, _, sigma, _, cand = MODELS[model]
    rows, x, axis = load(model, cand)
    aroot = out / 'anchor' if cand is not None else out / 'heads'
    ridge(model, rows, x, axis, aroot / 'ridge', seeds=seeds)
    mt = mlp(model, rows, x, axis, aroot / 'mlp', check_fixed=True, seeds=seeds)
    if not report:
        return None
    rt = ridge_table(rows, aroot / 'ridge')
    rep = dict(model=model, candidate_positions=axis, sigma=sigma, rows=[])
    for target in TARGETS:
        for seed in SEEDS:
            o = old_ridge_any(model, seed, target)
            r = rt[target][seed]
            row = dict(target=target, seed=seed, ridge_new=r['selected_test_r2'], ridge_new_layer=r['selected_idx'] + 1)
            if o:
                row.update(ridge_old=o['r2'], ridge_old_layer=o['layer'], ridge_diff=r['selected_test_r2'] - o['r2'])
                if o['pred'] is not None:
                    d = aroot / 'ridge' / f'{TASK}_{seed}_pca16_{KEY}' / target / 'predictions.npz'
                    with np.load(d) as z:
                        row['ridge_pred_maxdiff'] = float(np.abs(z['prediction'] - o['pred']).max())
            m = mt[seed][target]
            om = old_mlp(model, seed, target)
            row.update(mlp_fixed_new=m['fixed_selected_test_r2'], mlp_fixed_new_layer=m['fixed_selected_idx'] + 1,
                       mlp_new=m['selected_test_r2'], mlp_new_layer=m['selected_idx'] + 1)
            if om:
                row.update(mlp_old=om['r2'], mlp_old_layer=om['layer'], mlp_fixed_diff=m['fixed_selected_test_r2'] - om['r2'])
                if len(om['all_test']) == len(m['layers']):
                    row['mlp_fixed_perlayer_maxdiff'] = float(max(abs(a['fixed']['test_r2'] - b) for a, b in zip(m['layers'], om['all_test'])))
                row['mlp_selection_flip'] = (m['fixed_selected_idx'] + 1) != om['layer']
            rep['rows'].append(row)
    for target in TARGETS:
        rr = [r for r in rep['rows'] if r['target'] == target]
        mean = lambda k: float(np.mean([r[k] for r in rr])) if all(k in r for r in rr) else None
        rep[f'mean3_{target}'] = {k: mean(k) for k in ('ridge_new', 'ridge_old', 'mlp_fixed_new', 'mlp_old', 'mlp_new')}
    rd = [abs(r['ridge_diff']) for r in rep['rows'] if 'ridge_diff' in r]
    md = [abs(rep[f'mean3_{t}']['mlp_fixed_new'] - rep[f'mean3_{t}']['mlp_old']) for t in TARGETS
          if rep[f'mean3_{t}']['mlp_old'] is not None]
    rep['ridge_max_abs_diff'] = max(rd) if rd else None
    rep['mlp_fixed_mean3_max_abs_diff'] = max(md) if md else None
    pl = [r['mlp_fixed_perlayer_maxdiff'] for r in rep['rows'] if 'mlp_fixed_perlayer_maxdiff' in r]
    rep['mlp_fixed_perlayer_max_abs_diff'] = max(pl) if pl else None
    rep['mlp_selection_flips'] = [(r['target'], r['seed']) for r in rep['rows'] if r.get('mlp_selection_flip')]
    mlp_ok = (not md or max(md) <= 0.02) or (bool(pl) and len(pl) == len(rep['rows']) and max(pl) <= 0.02)
    rep['anchor_ok'] = bool(rd) and max(rd) <= 0.01 and mlp_ok
    rep['anchor_missing'] = [k for k, v in (('ridge', rd), ('mlp', md)) if not v]
    (out / 'anchor_check.json').write_text(json.dumps(rep, indent=1))
    log(model=model, stage='anchor', **{f'{t}': rep[f'mean3_{t}'] for t in TARGETS})
    return rep


def full(model, out, seeds=SEEDS, report=True):
    _, _, sigma, nb, cand = MODELS[model]
    rows, x, axis = load(model)
    heads = out / 'heads'
    t0 = time.time()
    ridge(model, rows, x, axis, heads / 'ridge', seeds=seeds)
    log(model=model, stage='ridge', shape=list(x.shape), s=round(time.time() - t0, 1))
    mt = mlp(model, rows, x, axis, heads / 'mlp', seeds=seeds)
    log(model=model, stage='mlp_done', s=round(time.time() - t0, 1))
    if not report:
        return None
    rt = ridge_table(rows, heads / 'ridge')
    layers = [layer_number(a) for a in axis]
    R = pkg()['R']
    splits = {}
    for seed in SEEDS:
        tr, va, te = R.split_masks(rows, seed)
        g = np.array([str(r['group']) for r in rows])
        splits[seed] = dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()), train_groups=len(set(g[tr])),
                            val_groups=len(set(g[va])), test_groups=len(set(g[te])))
    J = dict(model=model, task=DESC, n_videos=len(rows), n_groups=len({r['group'] for r in rows}),
             seeds=SEEDS, splits=splits, sigma=sigma, n_blocks=nb, feature_key=KEY, axis=axis, layer=layers,
             layer_numbering='1-based transformer block index (blocks.i -> i+1; DINOv3 L06 -> 6; VGGT Lk -> aggregator '
                             'block-pair k); 0 = VGGT enc (patch encoder output). idx = 0-based position on the axis',
             targets={t: TARGET_DESC.get(t, t) for t in TARGETS},
             protocol=__doc__, mlp_grid=dict(wd=WDS, epochs=EPOCHS, fixed=FIXED, hidden=128, lr=1e-3), per_layer={}, selected={})
    for target in TARGETS:
        pl = []
        for i, a in enumerate(axis):
            ent = dict(idx=i, layer=layers[i], axis=a, rel_depth=layers[i] / nb)
            for rd in ('ridge', 'mlp', 'mlp_fixed'):
                ent[rd] = {}
                for seed in SEEDS:
                    if rd == 'ridge':
                        r = rt[target][seed]['layers'][i]
                        ent[rd][seed] = dict(val_r2=r['val_r2'], test_r2=r['test_r2'], alpha=r['alpha'], val_mse=r['val_mse'])
                    else:
                        r = mt[seed][target]['layers'][i]
                        if rd == 'mlp':
                            ent[rd][seed] = dict(val_r2=r['val_r2'], test_r2=r['test_r2'], wd=r['wd'], epochs=r['epochs'],
                                                 val_mse=r['val_mse'])
                        else:
                            ent[rd][seed] = dict(val_r2=r['fixed']['val_r2'], test_r2=r['fixed']['test_r2'], val_mse=r['fixed']['val_mse'])
                for k in ('val_r2', 'test_r2'):
                    ent[rd][f'mean3_{k}'] = float(np.mean([ent[rd][s][k] for s in SEEDS]))
            pl.append(ent)
        J['per_layer'][target] = pl
        sel = {}
        for rd in ('ridge', 'mlp', 'mlp_fixed'):
            common = max(pl, key=lambda e: (e[rd]['mean3_val_r2'], -e['idx']))
            if rd == 'ridge':
                ps = [rt[target][s]['selected_idx'] for s in SEEDS]
            elif rd == 'mlp':
                ps = [mt[s][target]['selected_idx'] for s in SEEDS]
            else:
                ps = [mt[s][target]['fixed_selected_idx'] for s in SEEDS]
            per_seed_test = [pl[i][rd][s]['test_r2'] for i, s in zip(ps, SEEDS)]
            sel[rd] = dict(common_layer=common['layer'], common_idx=common['idx'], common_rel_depth=common['rel_depth'],
                           common_val_r2=common[rd]['mean3_val_r2'], common_test_r2=common[rd]['mean3_test_r2'],
                           common_test_r2_per_seed=[common[rd][s]['test_r2'] for s in SEEDS],
                           per_seed_layers=[layers[i] for i in ps], per_seed_test_r2=per_seed_test,
                           per_seed_mean3_test_r2=float(np.mean(per_seed_test)),
                           test_peak_layer_descriptive=max(pl, key=lambda e: e[rd]['mean3_test_r2'])['layer'])
        J['selected'][target] = sel
    out.mkdir(parents=True, exist_ok=True)
    (out / f'layerwise_{model}.json').write_text(json.dumps(J, indent=1))
    (heads / 'README.txt').write_text(HEADS_README.format(desc=DESC, task=TASK, model=model, sigma=sigma, nb=nb, axis0=axis[0], axisn=axis[-1]))
    (heads / 'HEADS_DONE').write_text(time.strftime('%F %T'))
    log(model=model, stage='full_done', **{t: {rd: (J['selected'][t][rd]['common_layer'], round(J['selected'][t][rd]['common_test_r2'], 4))
                                              for rd in ('ridge', 'mlp')} for t in TARGETS})
    return J


def verify_heads(model, out):
    """Recompute predictions from the saved heads only (features + heads/ files) and compare with the stored predictions:
    ridge locked (val-selected) head per seed/target, ridge per-layer heads at the selected layer, MLP per-layer heads
    (both configs) at every layer.  Writes out/HEADS_OK on success (marker for the feature clean-up task)."""
    import torch
    ns = pkg()
    N = ns['N']
    from pkgbridge import predict_head, load_npz
    rows, x, axis = load(model)
    heads = out / 'heads'
    rep = dict(model=model, checks=[])
    for seed in SEEDS:
        rd = heads / 'ridge' / f'{TASK}_{seed}_pca16_{KEY}'
        lp = load_npz(rd / 'layer_preprocessing.npz')
        md = heads / 'mlp' / f'{TASK}_{seed}'
        mp = load_npz(md / 'layer_preprocessing.npz')
        for target in TARGETS:
            s = json.loads((rd / target / 'summary.json').read_text())
            i = s['setting']['layer'] - 1
            pr = load_npz(rd / target / 'predictions.npz')['prediction']
            lk = load_npz(rd / target / 'locked_head.npz')
            d1 = float(np.abs(predict_head(x[:, i], lk) - pr).max())
            lh = load_npz(rd / target / 'layer_heads.npz')
            z = ((x[:, i] - lp['pp_mean'][i]) / lp['pp_scale'][i]) @ lp['components'][i].T
            d2 = float(np.abs((z - lh['mean'][i]) @ lh['weight'][i] + lh['intercept'][i] - pr).max())
            dm = 0.
            for nm in ('mlp', 'mlp_fixed'):
                H = load_npz(md / target / f'layer_heads_{nm}.npz')
                P = load_npz(md / target / f'predictions_{nm}.npz')['prediction']
                for j in range(len(axis)):
                    params = {k: H[k][j] for k in ('0.weight', '0.bias', '2.weight', '2.bias')}
                    h = N.load_parameters(params, H['label_mean'][j], H['label_scale'][j], False, False)
                    zz = ((x[:, j] - mp['pp_mean'][j]) / mp['pp_scale'][j]) @ mp['components'][j].T
                    dm = max(dm, float(np.abs(N.predict(h, zz) - P[j]).max()))
            rep['checks'].append(dict(seed=seed, target=target, ridge_locked=d1, ridge_layer=d2, mlp_all_layers=dm))
    ok = all(c['ridge_locked'] < 1e-8 and c['ridge_layer'] < 1e-8 and c['mlp_all_layers'] < 1e-6 for c in rep['checks'])
    rep['ok'] = ok
    (out / 'heads_check.json').write_text(json.dumps(rep, indent=1))
    log(model=model, stage='verify_heads', ok=ok, worst=max(max(c['ridge_locked'], c['ridge_layer'], c['mlp_all_layers']) for c in rep['checks']))
    an = json.loads((out / 'anchor_check.json').read_text()) if (out / 'anchor_check.json').exists() else {}
    if ok and an.get('anchor_ok'):
        (out / 'HEADS_OK').write_text(time.strftime('%F %T'))
    elif ok:
        (out / 'ANCHOR_NOT_ALIGNED').write_text(json.dumps(dict(ridge=an.get('ridge_max_abs_diff'), mlp=an.get('mlp_fixed_mean3_max_abs_diff'))))
        log(model=model, stage='verify_heads', warning='anchor not aligned -> HEADS_OK withheld, features kept')
    return ok


HEADS_README = """Readout heads, {desc}, model {model} (an earlier pipeline stage, paper_runs_20261107_fill; code = an earlier pipeline stage friction_lw.py generalised)
sigma: {sigma} (None = no noise level; LTX/Cosmos use sigma* = t671 from the previous round)
layers: {nb} transformer blocks; axis from {axis0} to {axisn}.
LAYER NUMBERING: `layer` = 1-based block index (blocks.i -> i+1; DINOv3 Lnn -> nn; VGGT Lk -> aggregator block-pair k);
  layer 0 = VGGT 'enc' (patch-encoder output).  Arrays are stacked along the axis order (`idx`, 0-based).
  NOTE: the previous round's Genesis heads used 1-based POSITION numbers (setting.layer = idx+1 on that round's axis).
ridge/<task>_<seed>_pca16_ordered_target/
  layer_preprocessing.npz : pp_mean (L,D), pp_scale (L,D), components (L,16,D)  -- train+val refit (torch fp64 SVD)
  <target>/layer_heads.npz : per-layer ridge refit on train+val: alpha (L), mean (L,16), intercept, weight (L,16)
       prediction = ((x - pp_mean)/pp_scale) @ components.T ; y = (z - mean) @ weight + intercept
  <target>/locked_head.npz, predictions.npz, summary.json : val-selected layer (previous-round format; setting.layer = idx+1)
  feature_axis.json : axis names + layer numbers
mlp/{task}_<seed>/
  layer_preprocessing.npz : numpy Representation(pca16) on train+val per layer (pp_mean, pp_scale, components, layer, axis)
  <target>/layer_heads_mlp.npz       : val-selected (wd, epochs) per layer, refit on train+val: 0.weight (L,128,16), 0.bias,
                                        2.weight (L,1,128), 2.bias, label_mean, label_scale, wd, epochs, init_seed, layer
  <target>/layer_heads_mlp_fixed.npz : original fixed config (wd 0.01, 400 epochs)
       prediction = MLP(pad16(z)) * label_scale + label_mean, z as above with this folder's preprocessing (float32 net)
  <target>/predictions_<mlp|mlp_fixed>.npz : per-layer predictions for all videos (L,N), truth, split, episode_id
  result.json : per-layer val/test numbers incl. the full (wd, epochs) validation grid
"""


if __name__ == '__main__':
    raise SystemExit('library module: use shape_lw.py')
