"""an earlier pipeline stage: write all Genesis reverse / new-camera queue tasks (tag reverse_view) into T5/queue/pending (atomic tmp + rename).
Headers carry the peaks measured in the smoke tests (T5/report_V.txt) or, for LTX-2.5 (not run on the interactive node), the
night round's measured peaks for the same extractor."""
import os
import sys
from pathlib import Path

T5 = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'reverse_view_and_material_controls'))
Q = T5 / 'queue'
MW = str(T5 / 'bin/memwatch.sh')
EX = str(T5 / 'reverse_viewpoint/extract')
RO = str(T5 / 'reverse_viewpoint/readout')
FE = T5 / 'features/genesis_rv'
RES = T5 / 'results/genesis_reverse_viewpoint/per_model'
ALL = []


def task(name, gpu, host, cmd, env, cwd, after_task=(), depends=(), comment=''):
    for d in ('pending', 'running', 'done', 'failed'):
        if (Q / d / f'{name}.sh').exists():
            print('exists in', d, name)
            ALL.append(name)
            return
    for t in after_task:
        assert any((Q / d / f'{t}.sh').exists() for d in ('pending', 'running', 'done')), f'{name}: unknown dependency {t}'
    lines = ['#!/bin/bash', f'# GPU_MEM_GB={gpu}', f'# HOST_MEM_GB={host}', '# OWNER=V']
    if after_task:
        lines.append('# AFTER_TASK=' + ','.join(after_task))
    if depends:
        lines.append('# DEPENDS=' + ';'.join(str(d) for d in depends))
    if comment:
        lines.append('# ' + comment)
    lines += ['set -eo pipefail', f'source ~/miniforge3/etc/profile.d/conda.sh && conda activate {env}', f'cd {cwd}', cmd]
    tmp = Q / 'tmp' / f'{name}.sh'
    tmp.write_text('\n'.join(lines) + '\n')
    os.chmod(tmp, 0o755)
    os.replace(tmp, Q / 'pending' / f'{name}.sh')
    ALL.append(name)
    print('queued', name)


VIEWS = ('orig', 'yaw35', 'elev15')
B3 = 'mass,friction,kinematics'


def extraction():
    ext = {}
    for v in VIEWS:
        n = f'0_reverse_view_dinov3_vitl16_LOCALOK_perframe-{v}'
        task(n, 7, 3, f'export V_WIN=w32 V_VIEW={v} V_TASKS={B3}; {MW} pf-dinov3-{v} python -I perframe_v.py --model dinov3_vitl16 --shard 0/1',
             'diffusion_encoder', EX, comment=f'DINOv3-L per-frame features, frames 0..32, all 24 layers, view {v}, 420 videos (mass+friction+kinematics); ~16 min')
        ext.setdefault('dinov3_vitl16', []).append(n)
        for k in range(3):
            n = f'0_reverse_view_vggt_1b_perframe-{v}-s{k}of3'
            task(n, 25, 8, f'export V_WIN=w32 V_VIEW={v} V_TASKS={B3}; {MW} pf-vggt-{v}-s{k} python -I perframe_v.py --model vggt_1b --shard {k}/3',
                 'diffusion_encoder', EX, comment=f'VGGT-1B per-frame features, frames 0..32, enc + 24 layers, view {v}, shard {k}/3 of 420 videos; ~27 min')
            ext.setdefault('vggt_1b', []).append(n)
    n = '0_reverse_view_dinov3_vitl16_LOCALOK_reverse-check'
    task(n, 7, 3, f'export V_WIN=w32 V_VIEW=orig V_TASKS={B3}; {MW} revchk-dinov3 python -I perframe_v.py --model dinov3_vitl16 --shard 0/1 --reverse-check 6',
         'diffusion_encoder', EX, after_task=['0_reverse_view_dinov3_vitl16_LOCALOK_perframe-orig'],
         comment='encoder-level time-reversal check: frames 31..0 fed in reversed order vs stored forward per-frame features (6 videos)')
    ext['dinov3_vitl16'].append(n)
    n = '0_reverse_view_vggt_1b_LOCALOK_reverse-check'
    task(n, 25, 8, f'export V_WIN=w32 V_VIEW=orig V_TASKS={B3}; {MW} revchk-vggt python -I perframe_v.py --model vggt_1b --shard 0/3 --reverse-check 4',
         'diffusion_encoder', EX, after_task=['0_reverse_view_vggt_1b_perframe-orig-s0of3'],
         comment='encoder-level time-reversal check (4 videos)')
    ext['vggt_1b'].append(n)
    for m, env, g, h in (('vjepa21_vitl', 'vjepa_probe', 2, 3), ('qwen3vl_8b_vis', 'vjepa_probe', 3, 5)):
        for v in VIEWS:
            modes = 'ordered,reverse' if v == 'orig' else 'ordered'
            n = f'0_reverse_view_{m}_LOCALOK_venc-{v}'
            task(n, g, h, f'export V_WIN=w32 V_VIEW={v} V_TASKS=; {MW} {m}-{v} python -B venc_v.py --ckpt {m} --dataset main '
                 f'--tasks {B3} --modes {modes} --out-root {FE}/{v}/w32/venc', env, EX,
                 comment=f'{m}: frames 0..31, view {v}, modes {modes}, 420 videos (mass+friction+kinematics)')
            ext.setdefault(m, []).append(n)
    jobs = [('orig', 'rv', 'reverse', B3), ('orig', 'e0', 'ordered', 'friction'), ('yaw35', 'e0', 'ordered', B3), ('elev15', 'e0', 'ordered', B3)]
    for v, grp, mode, tasks in jobs:
        nsh = 2 if tasks == B3 else 1
        proto = FE / v / 'w33/store/ltx25_22b' / f'feature_protocol_{grp}.json'
        for k in range(nsh):
            n = f'0_reverse_view_ltx25_22b_NOLOCAL_{v}-{grp}-s{k}of{nsh}'
            task(n, 31, 60, f'export V_WIN=w33 V_VIEW={v} V_TASKS={tasks}; {MW} ltx-{v}-{grp}-s{k} python run_ltx_genesis_V.py --group {grp} '
                 f'--modes {mode} --sigma selected --shard {k}/{nsh} 2>&1 | grep -v "leaked\\|nanobind\\|skipped remainder\\|refleaks"',
                 'ltx25_probe', EX, depends=[proto] if k else (),
                 comment=f'LTX-2.5: frames 0..32 ({mode}), view {v}, batches {tasks}, shard {k}/{nsh}; GPU/HOST = night-round measured peaks')
            ext.setdefault('ltx25_22b', []).append(n)
        n = f'0_reverse_view_cosmos25_2b_LOCALOK_{v}-{grp}'
        task(n, 17, 6, f'export V_WIN=w33 V_VIEW={v} V_TASKS={tasks}; {MW} cosmos-{v}-{grp} python -I extract_cosmos_V.py --model cosmos25_2b '
             f'--group {grp} --modes {mode} --sigmas selected', 'cosmos_probe', EX,
             comment=f'Cosmos-Predict2.5-2B post-trained: frames 0..32 ({mode}), view {v}, batches {tasks}')
        ext.setdefault('cosmos25_2b', []).append(n)
    return ext


def readouts(ext):
    feat_dirs = {
        'dinov3_vitl16': [f'{v}/perframe/dinov3_vitl16_frame' for v in VIEWS],
        'vggt_1b': [f'{v}/perframe/vggt_1b_frame' for v in VIEWS],
        'vjepa21_vitl': [f'{v}/w32/venc/vjepa21_vitl' for v in VIEWS],
        'qwen3vl_8b_vis': [f'{v}/w32/venc/qwen3vl_8b_vis' for v in VIEWS],
        'ltx25_22b': [f'{v}/w33/store/ltx25_22b' for v in VIEWS],
        'cosmos25_2b': [f'{v}/w33/store/cosmos25_2b' for v in VIEWS],
    }
    allread = []
    for m, ex in ext.items():
        chk = f'1_reverse_view_{m}_LOCALOK_check'
        task(chk, 0, 4, f'python -I v_tc.py --model {m} --stage check', 'diffusion_encoder', RO, after_task=ex,
             comment=f'{m}: feature counts -> features/genesis_rv/EXTRACT_OK_{m}.json')
        anc = f'1_reverse_view_{m}_LOCALOK_anchor'
        task(anc, 3, 4, f'{MW} anchor-{m} python -I v_tc.py --model {m} --stage anchor', 'diffusion_encoder', RO, after_task=[chk],
             comment=f'{m}: anchor 1 (night heads on re-extracted normal features + Refit on friction reproduces the night table); '
                     'fails (rc 1, ANCHOR_FAIL) -> all dependents go to failed/')
        runs = []
        for t in ('mass', 'friction', 'kinematics'):
            for c in ('reverse', 'yaw35', 'elev15'):
                n = f'1_reverse_view_{m}_LOCALOK_run-{t}-{c}'
                task(n, 3, 3, f'{MW} run-{m}-{t}-{c} python -I v_tc.py --model {m} --stage run --task {t} --cond {c}', 'diffusion_encoder', RO,
                     after_task=[anc], comment=f'{m}: {t} batch, condition {c}, all layers, ridge + MLP, 3 splits (Refit)')
                runs.append(n)
        fx = []
        for t in ('mass', 'friction', 'kinematics'):
            n = f'1_reverse_view_{m}_LOCALOK_fixed-{t}'
            task(n, 1, 3, f'{MW} fixed-{m}-{t} python -I v_tc.py --model {m} --stage fixed --task {t}', 'diffusion_encoder', RO,
                 after_task=[anc], comment=f'{m}: {t} batch, night normal heads applied unchanged to reverse / yaw35 / elev15 (Fixed)')
            fx.append(n)
        mk = [RES / m / 'anchor/ANCHOR_OK', RES / m / 'friction/anchor_normal/HEADS_VERIFIED'] + \
             [RES / m / t / c / 'HEADS_VERIFIED' for t in ('mass', 'friction', 'kinematics') for c in ('reverse', 'yaw35', 'elev15')] + \
             [RES / m / t / 'FIXED_DONE' for t in ('mass', 'friction', 'kinematics')]
        ms = ' '.join(str(x) for x in mk)
        cmd = '\n'.join(f'bash {T5}/bin/clean_features.sh {d} {ms}' for d in feat_dirs[m])
        task(f'9_CLEAN_reverse_view_{m}_V', 0, 1, cmd, 'base', str(T5), after_task=[chk, anc] + runs + fx, depends=mk,
             comment=f'delete {m} features of this round (T5/features/genesis_rv/*/...{m}*) after anchor OK, heads verified, Fixed done')
        allread += [chk, anc] + runs + fx
    return allread


if __name__ == '__main__':
    ext = extraction()
    rd = readouts(ext)
    (T5 / 'reverse_viewpoint/tasks/ALL_V_TASKS.txt').write_text('\n'.join(ALL) + '\n')
    print(len(ALL), 'tasks')
