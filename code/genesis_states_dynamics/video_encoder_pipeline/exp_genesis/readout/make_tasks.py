"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGED = HERE / 'tasks_staged'
ENV = 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder'
ALL15 = ['vjepa2_vitl_256', 'vjepa2_vith_256', 'vjepa2_vitg_256', 'vjepa2_vitg_384', 'vjepa21_vitb', 'vjepa21_vitl',
         'vjepa21_vitg', 'vjepa21_vitG', 'videomaev2_b', 'videomaev2_g', 'videoprism_b', 'videoprism_l',
         'qwen3vl_2b_vis', 'qwen3vl_4b_vis', 'qwen3vl_8b_vis']
OLD_ROWS = ['videomaev2_b', 'vjepa21_vitb', 'vjepa21_vitl', 'videoprism_b', 'qwen3vl_8b_vis', 'vjepa21_vitG', 'vjepa2_vitg_384']
ALIGN = ['vjepa21_vitb', 'vjepa21_vitG']
LAYERS = {'vjepa2_vitl_256': 24, 'vjepa2_vith_256': 32, 'vjepa2_vitg_256': 40, 'vjepa2_vitg_384': 40, 'vjepa21_vitb': 12,
          'vjepa21_vitl': 24, 'vjepa21_vitg': 40, 'vjepa21_vitG': 48, 'videomaev2_b': 12, 'videomaev2_g': 40,
          'videoprism_b': 16, 'videoprism_l': 28, 'qwen3vl_2b_vis': 24, 'qwen3vl_4b_vis': 24, 'qwen3vl_8b_vis': 27}


def name(ck, part):
    return f'60_genesis_readout_{ck}_{part}'


def task(header, body):
    return header + '\n' + 'set -euo pipefail\n' + f'cd {HERE}\n{ENV}\n' + body.strip() + '\n'


def write(fname, text):
    STAGED.mkdir(exist_ok=True)
    p = STAGED / f'{fname}.task'
    tmp = STAGED / f'.{fname}.tmp'
    tmp.write_text(text)
    tmp.replace(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', default=','.join(ALL15))
    a = ap.parse_args()
    allnames = []
    for ck in a.ckpts.split(','):
        L = LAYERS[ck]
        h_main = 0.1 + 0.007 * L + (0.1 if ck in ALIGN else 0)
        align = (f'[ -e results/{ck}/align/align.json ] && grep -q \'"passed": true\' results/{ck}/align/align.json '
                 f'|| python align_check.py --ckpt {ck}\n') if ck in ALIGN else ''
        write(name(ck, 'main'), task(
            f'# gpu=1 vram_gb=3 ram_gb=8 threads=4 after=@EXTRACT:main:{ck} pool=any est_h={h_main:.1f}',
            align + f'[ -e results/{ck}/main/DONE.json ] || python run_main.py --ckpt {ck}'))
        write(name(ck, 'mlp'), task(
            f'# gpu=0 ram_gb=8 threads=8 after={name(ck, "main")} pool=any est_h={0.1 + 0.006 * L:.1f}',
            f'[ -e results/{ck}/main/MLP_DONE.json ] || OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python run_mlp.py --ckpt {ck} --workers 4'))
        write(name(ck, 'camera'), task(
            f'# gpu=1 vram_gb=3 ram_gb=12 threads=8 after=@EXTRACT:camera:{ck},{name(ck, "main")} pool=any est_h={0.2 + 0.006 * L:.1f}',
            f'[ -e results/{ck}/camera/DONE.json ] || OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python run_camera.py --ckpt {ck} --workers 4'))
        write(name(ck, 'shape'), task(
            f'# gpu=0 ram_gb=8 threads=4 after=@EXTRACT:shape:{ck},{name(ck, "main")} pool=any est_h=0.2',
            f'[ -e results/{ck}/shape/DONE.json ] || python run_shape.py --ckpt {ck}'))
        allnames += [name(ck, p) for p in ('main', 'mlp', 'camera', 'shape')]
        if ck in OLD_ROWS:
            write(name(ck, 'repro'), task(
                f'# gpu=0 ram_gb=8 threads=4 after={name(ck, "main")},{name(ck, "mlp")} pool=any est_h=0.2',
                f'python repro.py --ckpt {ck} --part main'))
            allnames.append(name(ck, 'repro'))
    if a.ckpts == ','.join(ALL15):
        cams = ' && '.join(f'python repro.py --ckpt {c} --part camera' for c in ['videomaev2_b', 'vjepa21_vitb', 'vjepa21_vitl'])
        write('61_genesis_readout_summarize', task(
            f'# gpu=0 ram_gb=8 threads=4 after={",".join(allnames)} pool=any est_h=0.3',
            f'{cams}\npython repro.py --ckpt videomaev2_b --part shape\npython summarize.py'))
    print('staged', len(list(STAGED.glob('*.task'))), 'tasks in', STAGED)


if __name__ == '__main__':
    main()
