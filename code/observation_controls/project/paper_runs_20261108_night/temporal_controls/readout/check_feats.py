"""an earlier pipeline stage: count the Genesis main-set feature files of one model; write T4/features/genesis_main/EXTRACT_OK_<model>.json
when complete (normal condition of its window for all 1332 videos; static/terminal/shuffle for mass+friction+kinematics;
venc models also the previous window (old) for mass+friction+kinematics+rotation, 4 conditions). Exit 1 if incomplete."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pfeat as PF

m = sys.argv[1]
win = PF.WINDOW[m]
TASKS9 = PF.D.TASKS
need = [(win, 'ordered', TASKS9)]
if PF.KIND[m] != 'frame':
    need += [(win, c, ['mass', 'friction', 'kinematics']) for c in ('static', 'terminal', 'shuffle')]
if PF.KIND[m] == 'venc':
    need += [('old', c, ['mass', 'friction', 'kinematics', 'rotation']) for c in PF.MODES]
rep, ok = [], True
for w, c, tasks in need:
    n = tot = 0
    for t in tasks:
        a, b = PF.count(m, w, c, t)
        n, tot = n + a, tot + b
    rep.append(dict(window=w, cond=c, tasks=tasks, n=n, total=tot))
    ok &= n == tot
for t in ('mass', 'friction', 'kinematics', 'rotation'):
    rs = PF.rows(t, win)[:2]
    x, axis = PF.load(m, win, 'ordered', rs)
    rep.append(dict(spot=t, shape=list(x.shape), n_axis=len(axis), first=axis[0], last=axis[-1]))
print(json.dumps(rep, indent=1))
if ok:
    (PF.FE / f'EXTRACT_OK_{m}.json').write_text(json.dumps(dict(model=m, at=time.strftime('%F %T'), counts=rep), indent=1))
    print('EXTRACT_OK', m)
else:
    sys.exit(1)
