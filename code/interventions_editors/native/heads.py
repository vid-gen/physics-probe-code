"""native-interventions fixed readouts, fit once on UNEDITED features and then frozen.

future heads : pooled predicted future tokens (PRED_POOLS as candidate 'layers') -> future target(s) of the scene.
ctx heads    : pooled context tokens z (CTX_POOLS) -> every scene variable (edited variable itself / non-targets).
Protocol = pooled-feature interventions / main readout protocol run_feature (pca16 on standardised features, ridge alpha grid ALPHAS, choose by validation
MSE, refit train+val), here in torch fp64 on GPU; every head is re-fitted with the original numpy probe_math code
and must agree (max |dpred|/std(y) < 1e-6) -> heads_summary.json['gpu_vs_numpy'].
Outputs RES/heads/<scene>_<seed>/{future,ctx}__<target>.npz, RES/heads/<scene>_<seed>/heads_summary.json,
RES/heads/<scene>_baseline_pooled.npz (pooled features of all episodes, manifest order).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import core as C

PM_DIR = Path(C._os.environ.get('PROBE_MATH_DIR', C._RELEASE_ROOT / 'code' / 'interventions_editors' / 'genesis_protocol' / 'physics_clearcontrast'))


def load_pooled(scene):
    import torch
    rows = C.label_rows(scene)
    pred = {k: [] for k in C.PRED_POOLS}
    ctx = {k: [] for k in C.CTX_POOLS}
    for r in rows:
        d = torch.load(C.FEAT / scene / f"{r['episode_id']}.pt", mmap=True, weights_only=True)
        assert d['episode_id'] == r['episode_id']
        for k in pred:
            pred[k].append(d['pred_pool'][k].double().numpy())
        for k in ctx:
            ctx[k].append(d['ctx_pool'][k].double().numpy())
    return rows, {k: np.stack(v) for k, v in pred.items()}, {k: np.stack(v) for k, v in ctx.items()}


def numpy_reference(variants, y, tr, va):
    if str(PM_DIR) not in sys.path:
        sys.path.insert(0, str(PM_DIR))
    import probe_math as M
    dev = tr | va
    best = None
    for li, (name, X) in enumerate(variants):
        pre = M.Representation().fit(X[tr], 'pca16')
        z = pre.transform(X)
        f = M.decomposition(z[tr])
        st = []
        for a in M.ALPHAS:
            p = M.regress_predict(M.fit_decomposed(f, y[tr], a), z[va])
            st.append((float(np.mean((p - y[va]) ** 2)), a))
        vl, a = min(st)
        pre2 = M.Representation().fit(X[dev], 'pca16')
        z2 = pre2.transform(X)
        pred = M.regress_predict(M.fit_decomposed(M.decomposition(z2[dev]), y[dev], a), z2)
        key = (vl, li + 1, a)
        if best is None or key < best[0]:
            best = (key, name, pred)
    return best


def fit_all(scene):
    rows, pred, ctx = load_pooled(scene)
    eid = np.array([r['episode_id'] for r in rows])
    C.save_npz(C.RES / 'heads' / f'{scene}_baseline_pooled.npz', episode_id=eid,
               **{f'pred__{k}': v for k, v in pred.items()}, **{f'ctx__{k}': v for k, v in ctx.items()})
    spec = C.SCENES[scene]
    groups = np.array([r['group'] for r in rows])
    allsum = {}
    for seed in C.SEEDS:
        tr, va, te = C.split_masks(rows, seed)
        out = C.RES / 'heads' / f'{scene}_{seed}'
        summ = dict(scene=scene, seed=seed, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()), heads={},
                    gpu_vs_numpy={})
        jobs = [('future', t, [(k, pred[k]) for k in C.PRED_POOLS]) for t in spec['future']]
        jobs += [('ctx', v, [(k, ctx[k]) for k in C.CTX_POOLS]) for v in spec['vars']]
        for kind, target, variants in jobs:
            y = np.array([r[target] for r in rows], float)
            head, grid = C.fit_head(variants, y, tr, va)
            X = dict(variants)[head['variant']]
            p = C.head_predict(head, X)
            ref = numpy_reference(variants, y, tr, va)
            diff = float(np.max(np.abs(ref[2] - p)) / np.std(y))
            same = ref[1] == head['variant']
            summ['gpu_vs_numpy'][f'{kind}__{target}'] = dict(max_rel_diff=diff, same_variant=same, numpy_variant=ref[1])
            if not same or diff >= 1e-6:
                print('WARNING gpu/numpy head mismatch', kind, target, ref[1], head['variant'], diff, flush=True)
            C.save_npz(out / f'{kind}__{target}.npz', **{k: v for k, v in head.items() if k not in ('variant',)},
                       variant=np.array(head['variant']), test_prediction=p[te], test_truth=y[te], test_episode_id=eid[te])
            summ['heads'][f'{kind}__{target}'] = dict(variant=head['variant'], alpha=head['alpha'], val_r2=head['val_r2'],
                                                      test_r2=C.r2(y[te], p[te]), train_val_r2=C.r2(y[tr | va], p[tr | va]))
        C.dump(out / 'heads_summary.json', summ)
        allsum[seed] = summ['heads']
        print(scene, seed, {k: (v['variant'], round(v['val_r2'], 3), round(v['test_r2'] or 0, 3)) for k, v in summ['heads'].items()}, flush=True)
    return allsum


if __name__ == '__main__':
    fit_all(sys.argv[1])
