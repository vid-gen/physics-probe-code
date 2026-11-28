"""Reproduction from the saved PCA16 coordinates of the graded-edit run (no features needed; previous observation window).
For every (model, scene, seed, future) of paper_runs_20261105/results/pooled_interventions/main: z = heads/.../leace.npz:z_pca16
and the locked future head -> RC.run_cell (LEACE + random_support + random_full); compare LEACE and random_support with
the saved summary.json.  These outputs are the "old_window_savedz" rows used for the Table 21 "PCA16 full random" column.
usage: python run_random_controls_saved_coordinates.py [models...]
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_controls as RC
SAVED_RUN = RC.ROOT / 'paper_runs_20261105/results/pooled_interventions/main'
OUT = RC.ROOT / 'paper_runs_20261108_night/res/random_controls/old_window_savedz'
MODELS = sys.argv[1:] or ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'vggt_1b', 'ltx25_22b', 'cosmos25_2b']
cmp = []
for m in MODELS:
    for cell in sorted((SAVED_RUN / 'heads' / m).iterdir()):
        task, seed, future = cell.name.split('_', 2)
        seed = int(seed)
        L = np.load(cell / 'leace.npz')
        H = np.load(cell / 'future_head.npz')
        rows = RC.rows_with_labels(task)
        assert np.array_equal(L['episode_id'], np.array([r['episode_id'] for r in rows]))
        t0 = time.time()
        res = RC.run_cell(m, task, seed, future, rows, L['z_pca16'], (H['mean'], H['intercept'], H['weight']),
                           out=OUT / m / cell.name, meta=dict(source='saved z_pca16 of ' + str(cell.relative_to(RC.ROOT))))
        old = json.loads((SAVED_RUN / m / cell.name / 'summary.json').read_text())
        d_le = d_rs = 0.0
        for tag in ('P', 'S', 'I', 'F'):
            for a_new, a_old in zip(res['edits'][tag]['deletion'], old['edits'][tag]['deletion']):
                assert a_new['alpha'] == a_old['alpha']
                for k_new, k_old in ((a_new.get('future_frac_oracle'), a_old.get('future_frac_oracle')),):
                    if None not in (k_new, k_old):
                        d_le = max(d_le, abs(k_new - k_old))
                rn = a_new.get('random_support', {}).get('future_frac_oracle_median')
                ro = a_old.get('random_support', {}).get('future_frac_oracle_median')
                if None not in (rn, ro):
                    d_rs = max(d_rs, abs(rn - ro))
        d_base = abs(res['baseline_future_r2'] - old['baseline_future_r2'])
        cmp.append(dict(model=m, cell=cell.name, max_abs_diff_leace_frac=d_le, max_abs_diff_random_support_frac=d_rs,
                        abs_diff_baseline_r2=d_base, s=round(time.time() - t0, 1)))
        print(json.dumps(cmp[-1]), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
tag = '_'.join(MODELS) if len(MODELS) < 6 else 'all'
(OUT / f'reproduction_vs_previous_{tag}.json').write_text(json.dumps(cmp, indent=1))
print('MAX', max(c['max_abs_diff_leace_frac'] for c in cmp), max(c['max_abs_diff_random_support_frac'] for c in cmp),
      max(c['abs_diff_baseline_r2'] for c in cmp))
