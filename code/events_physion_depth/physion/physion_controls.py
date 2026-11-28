#!/usr/bin/env python3
"""Label-only reference controls for the Physion++ mass and speed readouts (Tables 9 and 16).

The computation below is copied verbatim from the script that built the internal Physion++ result table
(only the table formatting, which used no other numbers, is omitted):
  * scene identity: predict readout-set scene means (speed on all ten scenes, log10 mass on the two mass scenes);
  * simulator speed + scene: linear fit on the readout set of log10 mass on log10 observed mean speed, scene
    indicator and their interaction, evaluated on the test clips.
Input : $DATA_ROOT/physionpp/meta/trials.parquet (released as manifests/events_physion_depth/physion/trials.parquet)
Output: JSON with all control scores (stdout, and --out if given).
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, int); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def controls(T):
    ro = T[T.split == 'readout']; te = T[T.split == 'test']; tof = te[te.official]
    base = {}
    for task, col, msk in [('speed', 'y_speed', None), ('logmass', 'y_logmass', 'mass_task')]:
        rr = ro if msk is None else ro[ro[msk]]
        m = rr.groupby('scenario')[col].mean()
        for nm, tt in (('official', tof), ('all', te)):
            t2 = tt if msk is None else tt[tt[msk]]
            base[f'{task}_{nm}'] = r2(t2[col], t2.scenario.map(m))
    mt = T[T.mass_task]; mro = mt[mt.split == 'readout']; mte = mt[mt.split == 'test']
    Xs = lambda d: np.c_[np.ones(len(d)), d.y_logspeed, (d.scenario == 'mass_waterpush').astype(float), d.y_logspeed * (d.scenario == 'mass_waterpush')]
    wls = np.linalg.lstsq(Xs(mro), mro.y_logmass.values, rcond=None)[0]
    pm = Xs(mte) @ wls
    base['logmass_from_speed_all'] = r2(mte.y_logmass, pm)
    base['logmass_from_speed_official'] = r2(mte.y_logmass[mte.official], pm[mte.official.values])
    for sc in ('mass_collision', 'mass_waterpush'):
        k = (mte.scenario == sc).values
        base[f'logmass_from_speed_{sc}'] = r2(mte.y_logmass.values[k], pm[k])
    pri = ro.groupby('scenario').y_ocp.mean()
    base['ocp_auroc_official'] = auroc(tof.y_ocp, tof.scenario.map(pri))
    base['ocp_auroc_all'] = auroc(te.y_ocp, te.scenario.map(pri))
    base['ocp_acc_all'] = float(((te.scenario.map(pri) >= .5) == te.y_ocp).mean())
    base['ocp_majority_all'] = float(max(te.y_ocp.mean(), 1 - te.y_ocp.mean()))
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', default=str(Path(os.environ.get('DATA_ROOT', '.')) / 'physionpp' / 'meta' / 'trials.parquet'))
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    base = controls(pd.read_parquet(a.trials))
    s = json.dumps(base, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s)


if __name__ == '__main__':
    main()
