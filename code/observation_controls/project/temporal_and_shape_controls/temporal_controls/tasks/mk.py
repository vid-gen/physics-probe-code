"""an earlier pipeline stage: write a queue task atomically (tmp outside pending/, then rename)."""
import os
from pathlib import Path

T4 = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls'))
Q = T4 / 'queue'
MW = str(T4 / 'bin/memwatch.sh')


def task(name, gpu, host, cmd, env='diffusion_encoder', cwd=None, after_task=(), depends=(), comment='', force=False):
    for d in ('pending', 'running', 'done'):
        if (Q / d / f'{name}.sh').exists() and not force:
            print('exists in', d, name)
            return False
    lines = ['#!/bin/bash', f'# GPU_MEM_GB={gpu}', f'# HOST_MEM_GB={host}', '# OWNER=P']
    if after_task:
        lines.append('# AFTER_TASK=' + ','.join(after_task))
    if depends:
        lines.append('# DEPENDS=' + ';'.join(depends))
    if comment:
        lines.append('# ' + comment)
    lines += ['set -eo pipefail', f'source ~/miniforge3/etc/profile.d/conda.sh && conda activate {env}']
    if cwd:
        lines.append(f'cd {cwd}')
    lines.append(cmd)
    tmp = Q / 'tmp' / f'{name}.sh'
    tmp.write_text('\n'.join(lines) + '\n')
    os.chmod(tmp, 0o755)
    os.replace(tmp, Q / 'pending' / f'{name}.sh')
    print('queued', name)
    return True
