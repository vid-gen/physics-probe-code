#!/usr/bin/env python3
"""per model -> 3 readout compute tasks (one per split seed), 1 assemble+heads-check task, 1 feature clean-up task."""
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.environ.get("VPLS_CODE", ""), "layerwise/genesis_friction/tasks"))
from mk import mk, MW, ENV, T2
RO = Path(os.environ.get("VPLS_CODE", "")) / 'layerwise/genesis_friction/readout'
SEEDS = [91801, 91802, 91803]
FEATDIR = {'dinov3_vitl16': 'dinov3_vitl16_frame', 'vggt_1b': 'vggt_1b_frame', 'cosmos25_2b': 'cosmos25_2b', 'ltx25_22b': 'ltx25_22b',
           'vjepa21_vitl': 'vjepa21_vitl', 'qwen3vl_8b_vis': 'qwen3vl_8b_vis', 'dinov3_vits16': 'dinov3_vits16_frame',
           'dinov3_vitb16': 'dinov3_vitb16_frame', 'dinov3_vith16plus': 'dinov3_vith16plus_frame', 'dinov3_vit7b16': 'dinov3_vit7b16_frame',
           'vjepa21_vitb': 'vjepa21_vitb', 'vjepa21_vitg': 'vjepa21_vitg', 'vjepa21_vitG': 'vjepa21_vitG'}
EXT = {'dinov3_vitl16': ['0_LW_dinov3_vitl16_I-ext-friction-s0of1'],
       'vggt_1b': ['0_LW_vggt_1b_I-ext-friction-s0of2', '0_LW_vggt_1b_I-ext-friction-s1of2'],
       'cosmos25_2b': ['0_LW_cosmos25_2b_I-ext-friction-s0of1'], 'ltx25_22b': ['0_LW_ltx25_22b_I-ext-friction-s0of1'],
       'vjepa21_vitl': [], 'qwen3vl_8b_vis': [],
       'dinov3_vits16': ['0_LW_dinov3_vits16_I-ext-friction-s0of1'], 'dinov3_vitb16': ['0_LW_dinov3_vitb16_I-ext-friction-s0of1'],
       'dinov3_vith16plus': ['0_LW_dinov3_vith16plus_I-ext-friction-s0of1'],
       'dinov3_vit7b16': ['0_LW_dinov3_vit7b16_I-ext-friction-memtest', '0_LW_dinov3_vit7b16_I-ext-friction-s0of2', '0_LW_dinov3_vit7b16_I-ext-friction-s1of2'],
       'vjepa21_vitb': ['0_LW_vjepa21_vitb_I-ext-friction-s0of1'], 'vjepa21_vitg': ['0_LW_vjepa21_vitg_I-ext-friction-s0of1'],
       'vjepa21_vitG': ['0_LW_vjepa21_vitG_I-ext-friction-s0of1']}
GPU, HOST = 2, 8


def submit(model, local_done=False):
    pre = '1_LW' if model in ('dinov3_vits16', 'dinov3_vitb16', 'dinov3_vith16plus', 'dinov3_vit7b16', 'vjepa21_vitb', 'vjepa21_vitg', 'vjepa21_vitG') else '0_LW'
    env = ENV.format(env='diffusion_encoder') + f'\ncd {RO}'
    comp = []
    if local_done:
        dep = [str(T2 / f'results/genesis_friction/{model}/heads/mlp/friction_{s}/DONE.json') for s in SEEDS]
    else:
        dep = None
        for s in SEEDS:
            n = f'{pre}_{model}_I-ro-friction-s{s}'
            mk(n, GPU, HOST, f'{env}\n{MW} ro-{model}-{s} python -I friction_lw.py --model {model} --stage compute --seeds {s}',
               f'Genesis friction layer-wise readout, {model}, split seed {s}: ridge (GPU fp64) + MLP (CPU, val-selected wd/epochs + fixed) '
               f'on every block (+ previous-round candidate subset = anchor)', after=EXT[model] or None)
            comp.append(n)
    a = f'{pre}_{model}_I-ro-friction-assemble'
    mk(a, GPU, HOST, f'{env}\n{MW} ro-{model}-assemble python -I friction_lw.py --model {model} --stage assemble',
       f'assemble {model}: anchor_check.json, layerwise_{model}.json, heads README, heads check (HEADS_OK)',
       after=comp or None, depends=dep)
    mk(f'9_CLEAN_genesis_friction_{model}_I', 0, 1,
       f'bash {os.environ.get("VPLS_CODE", "")}/layerwise/image_properties/bin/clean_features.sh genesis_friction/{FEATDIR[model]} {T2}/results/genesis_friction/{model}/HEADS_OK',
       f'delete T2/features/genesis_friction/{FEATDIR[model]} after {model} readouts + heads check', after=[a],
       depends=[str(T2 / f'results/genesis_friction/{model}/HEADS_OK')])


if __name__ == '__main__':
    for m in sys.argv[1:]:
        submit(m.split(':')[0], local_done=m.endswith(':local'))
