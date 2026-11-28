"""Write native-interventions queue tasks  into OUTPUT_ROOT/tasks and move them atomically into OUTPUT_ROOT/queue/pending.

  python make_tasks.py extract friction rotation      # extraction tasks (each enqueues its own edit tasks at the end)
  python make_tasks.py edits friction                 # edit tasks of one scene (normally called by extract.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C

TASKDIR = C.T / 'tasks'
PENDING = C.T / 'queue' / 'pending'
HEAD = """#!/bin/bash
# GPU_MEM_GB={gpu}
# HOST_MEM_GB={host}
# native-interventions (V-JEPA2.1-L native predictor token-level LEACE): {desc}
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh; conda activate vjepa_probe
export PYTHONDONTWRITEBYTECODE=1
cd {here}
"""
ITERS = {91801: 100, 91802: 30, 91803: 30}


def put(name, body, gpu, host, desc, depends=None, after_task=None):
    TASKDIR.mkdir(parents=True, exist_ok=True)
    text = HEAD.format(gpu=gpu, host=host, desc=desc, here=HERE) + body + '\n'
    extra = ''
    if depends:
        extra += '# DEPENDS=' + ';'.join(str(p) for p in depends) + '\n'
    if after_task:
        extra += '# AFTER_TASK=' + ','.join(after_task) + '\n'
    if extra:
        lines = text.split('\n')
        text = '\n'.join(lines[:4] + [extra.rstrip('\n')] + lines[4:])
    (TASKDIR / name).write_text(text)
    os.chmod(TASKDIR / name, 0o755)
    for state in ('running', 'done'):
        if (C.T / 'queue' / state / name).exists():
            print('skip (already in queue/%s)' % state, name)
            return
    tmp = PENDING / f'.tmp_{name}'
    tmp.write_text(text)
    os.chmod(tmp, 0o755)
    tmp.replace(PENDING / name)
    print('queued', name)


def enqueue_extract(scene):
    put(f'0_native-interventions_vjepa21L_extract_{scene}.sh', f'python extract.py --scene {scene}', 6, 24,
        f'context tokens + baseline predictor + frozen heads, scene {scene}; enqueues the edit tasks')


def enqueue(scene):
    if (C.T / 'HOLD_EDITS').exists():
        print('HOLD_EDITS present: edit tasks not queued for', scene)
        return
    for seed in C.SEEDS:
        for var, role in C.SCENES[scene]['vars'].items():
            it = ITERS[seed] if role in C.CONTROL_ROLES else 0
            done = C.RES / 'edits' / f'{scene}_{seed}' / var / 'DONE'
            if done.exists():
                continue
            put(f'0_native-interventions_vjepa21L_edit_{scene}_{seed}_{var}.sh',
                f'python edit.py --scene {scene} --seed {seed} --var {var} --iters {it} --batch 4', 6, 24,
                f'edit {scene} seed {seed} var {var} ({role}), iters {it}')
    for seed in C.SEEDS:
        for var, role in C.SCENES[scene]['vars'].items():
            it = 30 if role in C.CONTROL_ROLES else 0
            if not (C.RES / 'edits_alltok' / f'{scene}_{seed}' / var / 'DONE').exists():
                put(f'0_native-interventions_vjepa21L_editAllTok_{scene}_{seed}_{var}.sh',
                    f'python edit.py --scene {scene} --seed {seed} --var {var} --iters {it} --batch 4 --weights all', 6, 24,
                    f'edit (all-token weights, appendix) {scene} seed {seed} var {var} ({role}), iters {it}')

SELECT = '0_native-interventions_vjepa21L_select_apply'
CAND_VARS = {'friction': ['friction_mu', 'speed_terminal'], 'rotation': ['damping_c', 'omega_terminal']}
CANDS = ['covw', 'objonly', 'clscenter', 'clsleace']
CHOICE = C.RES / 'apply_choice.json'


def enqueue_v2():
    """v2 (study design 2026-11-05): candidate apply rules (seed 91801, 20 control iterations) -> pre-registered
    selection (select_apply.py) -> main edits with the chosen rule (--apply auto, RES/edits_main)."""
    names = []
    for cand in CANDS:
        for scene, vs in CAND_VARS.items():
            for var in vs:
                nm = f'0_native-interventions_vjepa21L_cand-{cand}_{scene}_91801_{var}'
                names.append(nm)
                put(nm + '.sh', f'python edit.py --scene {scene} --seed 91801 --var {var} --iters 20 --batch 4 '
                    f'--apply {cand} --out-root cand_{cand}', 6, 24, f'v2 candidate apply={cand} {scene} {var}')
    put(SELECT + '.sh', 'python select_apply.py --no-enqueue', 0, 4,
        'pre-registered choice of the apply rule from the candidate runs -> RES/apply_choice.json', after_task=names)
    for scene in ('friction', 'rotation'):
        for seed in C.SEEDS:
            for var, role in C.SCENES[scene]['vars'].items():
                it = ITERS[seed] if role in C.CONTROL_ROLES else 0
                put(f'0_native-interventions_vjepa21L_editMain_{scene}_{seed}_{var}.sh',
                    f'python edit.py --scene {scene} --seed {seed} --var {var} --iters {it} --batch 4 --apply auto '
                    f'--out-root edits_main', 6, 24, f'v2 main edit (chosen apply rule) {scene} seed {seed} var {var} ({role})',
                    depends=[CHOICE], after_task=[SELECT])


def enqueue_p14():
    """native-predictor interventions friction on the pooled-feature pipeline's decorrelated data (mu and terminal speed sampled independently).  Queued now, gated by DEPENDS:
    extract waits for the pooled-feature pipeline's labels_decorrelated.json (written last by build_manifest.py, after all 256 episodes exist);
    main edits (chosen apply rule) also wait for the v2 selection; all-token edits = appendix."""
    scene = 'friction_p14'
    spec = C.SCENES[scene]
    ext = f'1_native-interventions_vjepa21L_extract_{scene}'
    put(ext + '.sh', f'python extract.py --scene {scene} --no-enqueue', 6, 24,
        f'context tokens + baseline predictor + frozen heads, scene {scene} (B decorrelated data)',
        depends=[spec['labels'].with_suffix('.json'), spec['manifest'], spec['labels']])
    for w in ('obj', 'all'):
        for seed in C.SEEDS:
            for var, role in spec['vars'].items():
                dep = [C.FEAT / scene / 'COMPLETE', C.RES / 'heads' / f'{scene}_{seed}' / 'heads_summary.json']
                aft = [ext]
                if w == 'obj':
                    it, nm, flag = (ITERS[seed] if role in C.CONTROL_ROLES else 0), 'edit', ' --apply auto --out-root edits_main'
                    dep, aft = dep + [CHOICE], aft + [SELECT]
                else:
                    it, nm, flag = (30 if role in C.CONTROL_ROLES else 0), 'editAllTok', ' --weights all'
                put(f'1_native-interventions_vjepa21L_{nm}_{scene}_{seed}_{var}.sh',
                    f'python edit.py --scene {scene} --seed {seed} --var {var} --iters {it} --batch 4{flag}', 6, 24,
                    f'{nm} {scene} seed {seed} var {var} ({role}), iters {it}, weights {w}',
                    depends=dep, after_task=aft)


DOSE_CTRL_DIR = C.T / 'results' / 'native_dose_controls'


def enqueue_dosectrl():
    """per-dose controls : per-dose controls for native-predictor interventions with the chosen apply rule, ALL test videos, 3 seeds:
    10 norm-matched random_full directions (paired across doses) + 1 shuffled-label LEACE (global permutation for
    signed omega) per dose; one task per (scene, seed, var, dose).  Heads = RES/heads (native-interventions), erasers saved per run."""
    n = 0
    for scene, vs in (('friction', ['friction_mu', 'speed_terminal']), ('rotation', ['damping_c', 'omega_terminal'])):
        for seed in C.SEEDS:
            for var in vs:
                for dose in ('0.25', '0.5', '0.75', '1'):
                    put(f'0_dosectrl_vjepa21L_dosectrl_{scene}_{seed}_{var}_d{dose}.sh',
                        f'python edit.py --scene {scene} --seed {seed} --var {var} --apply auto --dose-controls 10 '
                        f'--shuffle-draws 1 --doses {dose} --batch 4 --out {DOSE_CTRL_DIR}/{scene}_{seed}/{var}/d{dose}', 5, 24,
                        f'per-dose controls {scene} seed {seed} {var} dose {dose}', depends=[CHOICE])
                    n += 1
    put('0_native-interventions_vjepa21L_save_erasers.sh', 'python save_erasers.py friction rotation friction_p14', 3, 16,
        'save every LEACE eraser (main clsleace / v1 / all-token) to RES/heads/leace before features are deleted',
        depends=[C.FEAT / 'friction_p14' / 'COMPLETE'])
    return n


def enqueue_dosectrl_global():
    """per-dose controls addendum: global-permutation shuffled-label LEACE for mu, speed, c (1 draw per dose, 3 seeds, all test videos)."""
    n = 0
    for scene, vs in (('friction', ['friction_mu', 'speed_terminal']), ('rotation', ['damping_c'])):
        for seed in C.SEEDS:
            for var in vs:
                put(f'0_dosectrl_vjepa21L_globalshuffle_{scene}_{seed}_{var}.sh',
                    f'python edit.py --scene {scene} --seed {seed} --var {var} --apply auto --dose-controls 0 '
                    f'--shuffle-draws 1 --shuffle-mode global --batch 4 --out {DOSE_CTRL_DIR}/{scene}_{seed}/{var}/globalshuffle', 5, 24,
                    f'per-dose global-permutation shuffle {scene} seed {seed} {var} (all doses)', depends=[CHOICE])
                n += 1
    return n


if __name__ == '__main__':
    if sys.argv[1] == 'dosectrl_global':
        print(enqueue_dosectrl_global())
        raise SystemExit
    if sys.argv[1] == 'dosectrl':
        print(enqueue_dosectrl())
        raise SystemExit
    if sys.argv[1] == 'p14':
        enqueue_p14()
        raise SystemExit
    if sys.argv[1] == 'v2':
        enqueue_v2()
        raise SystemExit
    what, scenes = sys.argv[1], sys.argv[2:]
    for s in scenes:
        (enqueue_extract if what == 'extract' else enqueue)(s)
