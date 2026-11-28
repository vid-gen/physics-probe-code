"""Save every LEACE eraser used by the native-predictor interventions and per-dose controls into RES/heads/leace/ so the results survive deletion of the token features.

Refits (deterministic, same TokenStats code as edit.py) for each scheme / scene / seed / variable:
  main     = clsleace : obj_{mean,a,b} (coverage-weighted stats, applied to tokens with coverage > 0) and
                        bg_{mean,a,b} (stats of coverage-0 tokens, applied to them)
  v1       = obj-weighted stats, same map on every token        -> obj_{mean,a,b}
  alltok   = unweighted stats, same map on every token          -> obj_{mean,a,b}
Each run's own edit.py also writes eraser.npz next to its summary.json (runs started after 2026-11-06 01:00);
this script covers the earlier ones and is the canonical copy.
  python save_erasers.py friction rotation [friction_p14]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch

import core as C

OUT = C.RES / 'heads' / 'leace'


def main(scenes):
    torch.set_num_threads(4)
    for scene in scenes:
        rows = C.label_rows(scene)
        eid = np.array([r['episode_id'] for r in rows])
        for seed in C.SEEDS:
            tr, va, te = C.split_masks(rows, seed)
            dv = np.flatnonzero(tr | va)
            recs = [torch.load(C.FEAT / scene / f'{e}.pt', mmap=True, weights_only=True) for e in eid[dv]]
            zs = [r['z'] for r in recs]
            stats = {'obj': C.TokenStats(zs, [r['cov_ctx'] for r in recs]),
                     'bg': C.TokenStats(zs, [(r['cov_ctx'] == 0).float() for r in recs]),
                     'all': C.TokenStats(zs, None)}
            for var in C.SCENES[scene]['vars']:
                y = np.array([rows[i][var] for i in dv], float)
                er = {k: s.fit(y) for k, s in stats.items()}
                chk = {k: s.check(er[k], y)[0] for k, s in stats.items()}
                for scheme, parts in (('main_clsleace', (('obj', 'obj'), ('bg', 'bg'))), ('v1_objweighted', (('obj', 'obj'),)),
                                      ('alltok', (('obj', 'all'),))):
                    kw = {}
                    for nm, src in parts:
                        for k, t in zip(('mean', 'a', 'b'), er[src]):
                            kw[f'{nm}_{k}'] = t.cpu().numpy()
                        kw[f'{nm}_cov_ratio_after'] = np.float64(chk[src])
                    C.save_npz(OUT / scheme / f'{scene}_{seed}' / f'{var}.npz', var=np.array(var), scene=np.array(scene),
                               seed=np.int64(seed), n_dev_videos=np.int64(len(dv)), dev_episode_id=eid[dv], **kw,
                               note=np.array('component(x) = ((x - mean) @ a) b^T'))
                print(scene, seed, var, {k: f'{v:.1e}' for k, v in chk.items()}, flush=True)
            del recs, zs, stats
            torch.cuda.empty_cache()
    (OUT / f'DONE_{"_".join(scenes)}').write_text('ok\n')


if __name__ == '__main__':
    main(sys.argv[1:])
