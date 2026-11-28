"""native-interventions diagnosis of the obj-weighted LEACE edit (seed 91801, every scene variable): where does the edit move tokens?

For each variable: eraser fitted as in edit.py (--weights obj).  On the TEST videos, split tokens into
  obj  (coverage >= 0.5), edge (0 < coverage < 0.5), bg (coverage == 0)
and report per class: mean token norm, mean |delta| of the dose-1 erase, the eraser coordinate s = (x - mu) . a
(mean / sd), and the shift along the edit direction b_hat in units of the UNEDITED sd of that class along b_hat
(|delta . b_hat| / sd_class(x . b_hat)) -> how far outside the class's own distribution the edit pushes the token.
Reference: the dev object-token (weighted) sd of s.
Also the label-shuffle diagnosis: |cos(b_null, b_true)|, null delta norm vs true, between-group share of label variance.
  python diag.py > RES/diag/diag_seed91801.txt
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch

import core as C

SEED = 91801
torch.set_num_threads(4)
dev_ = 'cuda'


def main():
    for scene in ('friction', 'rotation'):
        rows = C.label_rows(scene)
        tr, va, te = C.split_masks(rows, SEED)
        dv = tr | va
        eid = np.array([r['episode_id'] for r in rows])
        groups = np.array([r['group'] for r in rows])
        recs = [torch.load(C.FEAT / scene / f'{e}.pt', mmap=True, weights_only=True) for e in eid]
        stats = C.TokenStats([recs[i]['z'] for i in np.flatnonzero(dv)], [recs[i]['cov_ctx'] for i in np.flatnonzero(dv)],
                             device=dev_)
        zt = torch.stack([recs[i]['z'] for i in np.flatnonzero(te)]).to(dev_).double()
        cov = torch.stack([recs[i]['cov_ctx'] for i in np.flatnonzero(te)]).to(dev_).double()
        cls = {'obj': cov >= .5, 'edge': (cov > 0) & (cov < .5), 'bg': cov == 0}
        print(f'\n=== {scene} seed {SEED}: test videos {int(te.sum())}; token share obj/edge/bg = '
              + ' / '.join(f'{float(m.double().mean()):.4f}' for m in cls.values()))
        print('    token norm (unedited) obj/edge/bg = ' + ' / '.join(f'{float(zt[m].norm(dim=-1).mean()):.2f}' for m in cls.values()))
        for var in C.SCENES[scene]['vars']:
            y = np.array([r[var] for r in rows])
            er = stats.fit(y[dv])
            mean, a, b = er
            bh = b / b.norm()
            s = (zt - mean) @ a
            delta = s[..., None].abs() * b.norm()
            proj = zt @ bh
            W = stats.W.sum()
            sdev = None
            num, den = 0., 0.
            for i in np.flatnonzero(dv)[:48]:
                x = recs[i]['z'].to(dev_).double()
                w = recs[i]['cov_ctx'].to(dev_).double()
                si = (x - mean) @ a
                num += float((w * si * si).sum()); den += float(w.sum())
            sdev = (num / den) ** .5
            line = f'  {var:20s} |b|={float(b.norm()):.2f}  dev-obj sd(s)={sdev:.3f}  '
            for k, m in cls.items():
                sd_cls = float(proj[m].std())
                line += (f'| {k}: s mean {float(s[m].mean()):+.2f} sd {float(s[m].std()):.2f}, |delta| {float(delta[m].mean()):.2f}, '
                         f'shift/sd_b {float((s[m].abs() * b.norm()).mean()) / sd_cls:.1f} ')
            print(line)
        rng = np.random.default_rng(SEED)
        devg = groups[dv]
        for var, role in C.SCENES[scene]['vars'].items():
            if role not in C.CONTROL_ROLES:
                continue
            y = np.array([r[var] for r in rows])[dv]
            gm = np.array([y[devg == g].mean() for g in devg])
            between = float(np.var(gm) / np.var(y))
            er = stats.fit(y)
            bt = er[2] / er[2].norm()
            cs, nr = [], []
            true_norm = float((((zt - er[0]) @ er[1]).abs() * er[2].norm()).mean())
            for _ in range(20):
                sh = y.copy()
                for g in np.unique(devg):
                    ix = np.flatnonzero(devg == g)
                    sh[ix] = rng.permutation(sh[ix])
                nu = stats.fit(sh)
                if nu is None:
                    continue
                cs.append(abs(float((nu[2] / nu[2].norm()) @ bt)))
                nr.append(float((((zt - nu[0]) @ nu[1]).abs() * nu[2].norm()).mean()))
            print(f'  shuffle {var:16s} between-group share of label var {between:.3f}; |cos(b_null,b_true)| median {np.median(cs):.3f} '
                  f'max {np.max(cs):.3f}; mean |delta| null {np.median(nr):.2f} vs true {true_norm:.2f}')


if __name__ == '__main__':
    main()
