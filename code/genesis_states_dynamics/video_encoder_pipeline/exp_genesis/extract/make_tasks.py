#!/usr/bin/env python3
"""Write queue tasks for the full Genesis extraction (one model load per task; merged main+camera+shape list).

  50_genesis_all_<ckpt>_extract[_partK].task        gpu=1, shard K/n of every dataset list
  50_genesis_main_<ckpt>_reprocheck.task            gpu=0, after all parts (7 ckpts with old locked heads)
Resource numbers come from the GPU smoke logs (logs/smoke_<ckpt>.log): mean s/sample per dataset (shared, time-sliced
GPUs), peak torch/JAX memory, max RSS. Usage: python make_tasks.py [--dry] [--part-hours 2.0] [--ckpts a,b]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VE = HERE.parents[2]
sys.path.insert(0, str(VE / 'code'))
from venc.registry import CKPTS

PENDING = VE / 'queue' / 'tasks_pending'
COUNTS = {'main': 1332, 'camera': 2664, 'shape': 320}
REPRO = ['vjepa21_vitG', 'vjepa2_vitg_384', 'vjepa21_vitb', 'vjepa21_vitl', 'videomaev2_b', 'videoprism_b',
         'qwen3vl_8b_vis']


def smoke_stats(ckpt):
    log = HERE / 'logs' / f'smoke_{ckpt}.log'
    txt = log.read_text(errors='replace')
    per = {}
    peak = 0.0
    for line in txt.splitlines():
        if line.startswith('{') and '"dataset_final"' in line:
            d = json.loads(line)
            per[d['dataset']] = d['mean_s']
            peak = max(peak, d.get('torch_peak_gib') or 0, d.get('jax_peak_gib') or 0)
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', txt)
    rss = int(m.group(1)) / 2**20 if m else 8.0
    assert set(per) == set(COUNTS), (ckpt, per)
    return per, peak, rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--part-hours', type=float, default=2.0)
    ap.add_argument('--ckpts', default=None)
    args = ap.parse_args()
    ckpts = args.ckpts.split(',') if args.ckpts else list(CKPTS)
    plan = []
    for ck in ckpts:
        per, peak, rss = smoke_stats(ck)
        est_h = sum(per[d] * n for d, n in COUNTS.items()) / 3600
        parts = max(1, math.ceil(est_h / args.part_hours))
        vram = math.ceil(peak * 1.3 + 1.5) + (2 if CKPTS[ck]['family'] == 'videoprism' else 0)
        weights_gb = 30 if ck == 'vjepa21_vitG' else 0
        ram = math.ceil(max(rss * 1.3 + 6, weights_gb + 10))
        env = CKPTS[ck]['env']
        names = []
        for k in range(parts):
            name = f'50_genesis_all_{ck}_extract' + (f'_part{k}' if parts > 1 else '')
            names.append(name)
            body = (f'# gpu=1 vram_gb={vram} ram_gb={ram} threads=4 after= pool=any est_h={est_h / parts:.2f}\n'
                    f'cd {HERE}\n'
                    f'source ~/miniforge3/etc/profile.d/conda.sh && conda activate {env}\n'
                    f'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
                    f'python extract_genesis.py --ckpt {ck} --dataset all --shard {k}/{parts}\n')
            plan.append((name, body))
        if ck in REPRO:
            body = (f'# gpu=0 vram_gb=0 ram_gb=8 threads=4 after={",".join(names)} pool=any est_h=0.1\n'
                    f'cd {HERE}\n'
                    f'source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe\n'
                    f'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4\n'
                    f'python check_repro.py --ckpt {ck} --modes ordered,static,terminal\n')
            plan.append((f'50_genesis_main_{ck}_reprocheck', body))
        print(f'{ck:18s} est_h={est_h:5.2f} parts={parts} vram={vram} ram={ram} '
              f'main={per["main"]:.2f}s cam={per["camera"]:.2f}s shape={per["shape"]:.2f}s')
    if args.dry:
        return
    PENDING.mkdir(parents=True, exist_ok=True)
    for name, body in plan:
        dst = PENDING / f'{name}.task'
        for state in ('running', 'done', 'failed'):
            if (VE / 'queue' / state / f'{name}.task').exists():
                print('skip (already in queue state %s): %s' % (state, name))
                break
        else:
            tmp = PENDING / f'.{name}.tmp'
            tmp.write_text(body)
            os.replace(tmp, dst)
            print('queued', dst.name)


if __name__ == '__main__':
    main()
