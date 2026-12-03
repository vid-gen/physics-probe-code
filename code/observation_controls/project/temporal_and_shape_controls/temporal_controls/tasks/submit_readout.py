"""an earlier pipeline stage: check / anchor / readout / fixed tasks for the Genesis main-set temporal-control table."""
import os
import sys
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/tasks'))
from mk import task, T4, MW, Q

RO = T4 / 'temporal_controls/readout'
RES = T4 / 'results/genesis_temporal/per_model'
MODELS = ['dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b']
TASKS = ['mass', 'friction', 'kinematics']
CONDS = {'ordered': 'normal', 'static': 'static', 'terminal': 'terminal', 'shuffle': 'shuffle'}
all_fixed = []
for m in MODELS:
    ext = sorted(p.stem for d in ('pending', 'running', 'done') for p in (Q / d).glob(f'0_temporal_{m}_*.sh'))
    assert ext, m
    chk = f'1_temporal_{m}_check-features'
    task(chk, 0, 4, f'python -I check_feats.py {m}', cwd=RO, after_task=ext, comment=f'{m}: feature file counts -> EXTRACT_OK')
    anc = f'1_temporal_{m}_anchor-old'
    task(anc, 4, 16, f'{MW} anchor-{m} python -I genesis_tc.py --model {m} --stage anchor', cwd=RO, after_task=[chk],
         comment=f'{m}: previous window/labels/positions -> previous numbers (ridge normal, temporal fixed/refit, MLP all layers)')
    for t in TASKS:
        runs = []
        for c, cd in CONDS.items():
            n = f'1_temporal_{m}_run-{t}-{cd}'
            task(n, 4, 8, f'{MW} run-{m}-{t}-{cd} python -I genesis_tc.py --model {m} --stage run --task {t} --cond {c}', cwd=RO,
                 after_task=[chk], depends=[str(RES / m / 'anchor_old/ANCHOR_OK')],
                 comment=f'{m}: {t} batch, condition {cd}, all layers, ridge + MLP, 3 splits (Refit; normal = reference heads)')
            runs.append(n)
        fx = f'1_temporal_{m}_fixed-{t}'
        task(fx, 2, 8, f'{MW} fixed-{m}-{t} python -I genesis_tc.py --model {m} --stage fixed --task {t}', cwd=RO, after_task=runs,
             comment=f'{m}: {t} batch, normal heads applied unchanged to static/terminal/shuffle (Fixed)')
        all_fixed.append(fx)
print(len(all_fixed))
