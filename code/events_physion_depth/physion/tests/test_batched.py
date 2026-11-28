"""Batched CV (FoldDesigns + batched_logistic / cv_ridge) must reproduce the per-fold reference path
(RowSpaceLogistic / Ridge, aligned to sklearn in test_readout.py). Run: python tests/test_batched.py [--device cuda] [--d 300]"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import readout_lib as rl
import readout_physionpp as R
dev = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
d = int(sys.argv[sys.argv.index('--d') + 1]) if '--d' in sys.argv else 300
torch.set_num_threads(4)
t = pd.read_parquet(R.DATA / 'meta' / 'trials.parquet').reset_index(drop=True)
G, M, _ = R.synthetic(t, L=1, D=d)
X = torch.as_tensor(G[0], dtype=torch.float64, device=dev)
ro = t.split.values == 'readout'; folds = t.cv5.values; y = t.y_ocp.values.astype(float)
rows_all = np.flatnonzero(ro)
props = sorted(t.property.unique())
groups = [np.flatnonzero(ro & (t.property.values == p)) for p in props]
res = {}; ok = True
t0 = time.time(); ref_u, _ = R.lr_cv(X, y, folds, rows_all, R.CS); ref_s = [R.lr_cv(X, y, folds, g, R.CS)[0] for g in groups]; t_ref = time.time() - t0
t0 = time.time()
fd = rl.FoldDesigns(X, [rows_all], folds); bu = np.nanmean(rl.cv_logistic(fd, y, R.CS)[0], 1)
fds = rl.FoldDesigns(X, groups, folds); bs = np.nanmean(rl.cv_logistic(fds, y, R.CS), 2)
t_b = time.time() - t0
res['logistic_unified_max_auc_diff'] = float(np.abs(bu - ref_u).max())
res['logistic_separate_max_auc_diff'] = float(np.abs(bs - np.stack(ref_s)).max())
ym = t.y_logmass.values.astype(float); rows_m = np.flatnonzero(ro & t.mass_task.values)
ys = t.y_speed.values.astype(float)
r_ref_m, _ = R.ridge_cv(X, np.nan_to_num(ym), folds, rows_m, R.ALPHAS); r_ref_s, _ = R.ridge_cv(X, ys, folds, rows_all, R.ALPHAS)
r_b_m = rl.cv_ridge(rl.FoldDesigns(X, [rows_m], folds), np.nan_to_num(ym), R.ALPHAS)[0]
r_b_s = rl.cv_ridge(fd, ys, R.ALPHAS)[0]
res['ridge_mass_max_r2_diff'] = float(np.abs(r_b_m - r_ref_m).max()); res['ridge_speed_max_r2_diff'] = float(np.abs(r_b_s - r_ref_s).max())
res.update(device=dev, d=d, t_reference_s=round(t_ref, 2), t_batched_s=round(t_b, 2))
ok = all(v <= 1e-6 for k, v in res.items() if k.endswith('diff'))
print(json.dumps(res, indent=1)); print('ALL OK' if ok else 'FAILED')
(HERE / '_results').mkdir(exist_ok=True)
json.dump(dict(ok=ok, **res), open(HERE / '_results' / f'test_batched_{dev.replace(":", "")}_d{d}.json', 'w'), indent=1)
sys.exit(0 if ok else 1)
