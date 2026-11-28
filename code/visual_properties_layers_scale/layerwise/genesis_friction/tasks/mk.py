#!/usr/bin/env python3
"""write a queue task (tmp outside pending/, then mv in). usage from python: mk(name, gpu, host, body, desc, depends=None, after=None)"""
import os, sys, time
from pathlib import Path
T2 = Path(os.path.join(os.environ.get("OUTPUT_ROOT", ""), "paper_runs_20261106_layerwise"))
TASKS = Path(os.environ.get("VPLS_CODE", "")) / 'layerwise/genesis_friction/tasks'
MW = TASKS / 'memwatch.sh'
ENV = 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate {env}'


def mk(name, gpu, host, body, desc, depends=None, after=None, submit=True):
    lines = ['#!/bin/bash', f'# GPU_MEM_GB={gpu}', f'# HOST_MEM_GB={host}', '# OWNER=I']
    if depends:
        lines.append('# DEPENDS=' + ';'.join(depends))
    if after:
        lines.append('# AFTER_TASK=' + ','.join(after))
    lines += [f'# {d}' for d in desc.strip().splitlines()]
    lines += ['set -eo pipefail', body.strip(), '']
    tmp = TASKS / 'staged' / f'{name}.sh'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text('\n'.join(lines))
    os.chmod(tmp, 0o755)
    if submit:
        for d in ('pending', 'running', 'done', 'failed'):
            assert not (T2 / 'queue' / d / f'{name}.sh').exists(), f'{name} already in {d}'
        os.replace(tmp, T2 / 'queue/pending' / f'{name}.sh')
    print(('submitted ' if submit else 'staged ') + name)
