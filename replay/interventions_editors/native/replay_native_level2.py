"""Level-2 replay of the native V-JEPA 2.1-L predictor interventions: released fixed readout heads applied to released
pooled features, compared with the released per-sample predictions.

  (a) future heads (readouts/interventions_editors/native_vjepa21/heads/<scene>_<seed>/future__<target>.npz) applied to the
      pooled predicted-token features of the unedited baseline (readouts/.../baseline_pooled_features/<scene>_baseline_pooled.npz,
      pool = head['variant'])  -> stored head test predictions and the 'baseline' row of every run's preds.npz;
  (b) context heads (ctx__<var>.npz) applied to the pooled context features of the baseline -> stored test predictions;
  (c) future heads applied to the pooled predicted-token features saved for every deletion/exchange strength
      (preds.npz keys pool__<condition>__<target>) -> the fut__<target> rows of preds.npz (incl. all Table 21 cells' inputs).
The edited token features themselves (9216 x 1024 per video) were not kept, so the token-level LEACE edit and the frozen
predictor pass cannot be replayed on CPU (Level 3, GPU: see RUN_COMMANDS_native.md).
usage: python replay_native_level2.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REL = HERE.parents[2]
sys.path.insert(0, str(REL / 'code' / 'interventions_editors' / 'native'))
import core as C

HEADS = REL / 'readouts' / 'interventions_editors' / 'native_vjepa21' / 'heads'
POOLED = REL / 'readouts' / 'interventions_editors' / 'native_vjepa21' / 'baseline_pooled_features'
RUNS = REL / 'predictions' / 'interventions_editors' / 'native' / 'runs'


def load(p):
    with np.load(p, allow_pickle=False) as d:
        h = {k: d[k] for k in d.files}
    if 'variant' in h:
        h['variant'] = str(h['variant'])
        h['intercept'] = float(h['intercept'])
    return h


def main():
    out = []
    for hd in sorted(HEADS.iterdir()):
        scene = hd.name.rsplit('_', 1)[0]
        pooled = load(POOLED / f'{scene}_baseline_pooled.npz')
        eid = list(pooled['episode_id'])
        for hf in sorted(hd.glob('*.npz')):
            h = load(hf)
            kind, target = hf.stem.split('__', 1)
            ix = np.array([eid.index(e) for e in h['test_episode_id']])
            X = pooled[('pred__' if kind == 'future' else 'ctx__') + h['variant']][ix]
            p = C.head_predict(h, X)
            e = float(np.max(np.abs(p - h['test_prediction'])))
            out.append(dict(check=f'{kind} head on baseline pooled features', run=hd.name, target=target, n=len(p), max_abs_err=e,
                            r2_released=C.r2(h['test_truth'], h['test_prediction']), r2_replay=C.r2(h['test_truth'], p)))
            if kind != 'future':
                continue
            for rd in sorted(RUNS.glob(f'{hd.name}/*/preds.npz')):
                d = load(rd)
                assert list(d['test_episode_id']) == list(h['test_episode_id'])
                names = list(d['cond_names'])
                mx, n = 0., 0
                for k in d:
                    if not (k.startswith('pool__') and k.endswith('__' + target)):
                        continue
                    cname = k[len('pool__'):-len('__' + target)]
                    p = C.head_predict(h, d[k])
                    mx = max(mx, float(np.max(np.abs(p - d[f'fut__{target}'][names.index(cname)]))))
                    n += 1
                out.append(dict(check='future head on saved pooled predicted tokens (all deletion/exchange strengths)',
                                run=f'{hd.name}/{rd.parent.name}', target=target, n=n * len(h['test_episode_id']), max_abs_err=mx,
                                r2_released='', r2_replay=''))
    with open(HERE / 'replay_native_level2_checks.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('checks', len(out), 'max_abs_err', max(r['max_abs_err'] for r in out),
          'n_predictions', sum(r['n'] for r in out))


if __name__ == '__main__':
    main()
