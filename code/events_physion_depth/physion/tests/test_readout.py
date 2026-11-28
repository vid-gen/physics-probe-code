"""Alignment checks (<=1e-6): row-space logistic vs ssv2 LogisticModel (sklearn-aligned, full d Newton) and
GPU ridge vs sklearn StandardScaler+Ridge(solver='svd'). Run: python tests/test_readout.py [--device cuda]"""
import sys, json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, __import__('os').environ.get('SSV2_READOUT_DIR', str(HERE.parents[1] / 'ssv2' / 'readout')))
import readout_lib as rl
from numerics import LogisticModel
from sklearn.linear_model import Ridge as SkRidge
from sklearn.preprocessing import StandardScaler

dev = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
torch.set_num_threads(4)
rng = np.random.default_rng(0)
res = {}
ok = True
for n, d in [(200, 500), (300, 50)]:
    X = rng.normal(size=(n, d)) * rng.uniform(0.1, 5, size=d) + rng.normal(size=d)
    wt = rng.normal(size=d) / np.sqrt(d)
    y = (X @ wt + 0.5 * rng.normal(size=n) > 0).astype(int)
    Xt = torch.as_tensor(X, dtype=torch.float64, device=dev)
    rs = rl.RowSpaceLogistic(Xt, torch.as_tensor(y, device=dev))
    Xte = rng.normal(size=(50, d)) * 2
    for C in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        w, b, _, info = rs.fit(C)
        ref = LogisticModel(C, device=dev).fit(X, y)
        dw = float(np.abs(w.cpu().numpy() - ref.coef_[0]).max()); db = abs(float(b) - ref.intercept_[0])
        p1 = torch.sigmoid(rs.decision(torch.as_tensor(Xte, device=dev), w, b)).cpu().numpy(); p2 = ref.predict_proba(Xte)
        dp = float(np.abs(p1 - p2).max())
        res[f'logistic n{n} d{d} C{C}'] = dict(max_coef_diff=dw, intercept_diff=db, max_prob_diff=dp, conv=info['converged'], ref_conv=ref.solver_info_['converged'])
        ok &= max(dw, db, dp) <= 1e-6
    yr = X @ wt + 0.3 * rng.normal(size=n)
    r = rl.Ridge(Xt, torch.as_tensor(yr, device=dev))
    alphas = [1e-2, 1, 100, 1e4]
    W = r.coefs(alphas)
    sc = StandardScaler().fit(X)
    for j, a in enumerate(alphas):
        sk = SkRidge(alpha=a, solver='svd').fit(sc.transform(X), yr)
        dw = float(np.abs(W[:, j].cpu().numpy() - sk.coef_).max())
        dp = float(np.abs(r.predict(torch.as_tensor(Xte, device=dev), W[:, j:j+1])[:, 0].cpu().numpy() - sk.predict(sc.transform(Xte))).max())
        res[f'ridge n{n} d{d} a{a}'] = dict(max_coef_diff=dw, max_pred_diff=dp)
        ok &= max(dw, dp) <= 1e-6
for k, v in res.items():
    print(k, {kk: (f'{vv:.2e}' if isinstance(vv, float) else vv) for kk, vv in v.items()})
out = HERE / '_results'; out.mkdir(exist_ok=True)
json.dump(dict(device=dev, ok=bool(ok), results=res), open(out / f'test_readout_{dev.replace(":", "")}.json', 'w'), indent=1)
print('ALL OK' if ok else 'FAILED')
sys.exit(0 if ok else 1)
