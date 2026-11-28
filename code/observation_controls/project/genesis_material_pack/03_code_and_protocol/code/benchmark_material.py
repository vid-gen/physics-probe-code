"""Remote-only same-card concurrency benchmark, launched as ONE queue task.

Runs 1/2/4 workers sequentially, same plan for each worker, isolated output paths.
All workers inherit the ONE CUDA_VISIBLE_DEVICES selected by the queue runner.
No worker is awaited implicitly; failures cause nonzero exit after all known PIDs finish.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--concurrency', default='1,2,4')
    a = p.parse_args()
    if socket.gethostname().split('.')[0] != os.environ.get('RUN_NODE', socket.gethostname().split('.')[0]):
        raise SystemExit('NOT_<node>')
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not cvd or ',' in cvd:
        raise SystemExit('benchmark requires exactly one queue-assigned GPU')
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMBA_NUM_THREADS='2')
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = {'host': socket.gethostname(), 'cuda_visible_devices': cvd, 'stages': []}
    for n in map(int, a.concurrency.split(',')):
        if n not in (1, 2, 4):
            raise ValueError('Only 1,2,4 workers permitted by benchmark resource declaration')
        stage = out / f'parallel_{n}'
        stage.mkdir(exist_ok=True)
        jobs = []
        start = time.time()
        snapshot = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total', '--format=csv'], capture_output=True, text=True)
        for worker in range(n):
            log = (stage / f'worker_{worker}.log').open('w')
            cmd = [sys.executable, str(Path(__file__).with_name('gen_material.py')), '--plan', str(Path(a.plan).resolve()), '--data', str(stage / f'worker_{worker}')]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
            jobs.append((proc, log))
        codes = []
        for proc, log in jobs:
            codes.append({'pid': proc.pid, 'exit_code': proc.wait()})
            log.close()
        result['stages'].append({'workers': n, 'elapsed_seconds': time.time() - start, 'processes': codes, 'path': str(stage), 'gpu_snapshot_before': snapshot.stdout})
        (out / 'benchmark.json').write_text(json.dumps(result, indent=2))
        if any(c['exit_code'] != 0 for c in codes):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
