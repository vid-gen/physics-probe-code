#!/usr/bin/env python3
"""friction-batch (128 videos) all-layer extraction tasks for the 6 main models (V-JEPA2.1-L / Qwen3-VL-8B were
extracted locally on the interactive node, 1 min each)."""
import os
import sys
sys.path.insert(0, os.path.join(os.environ.get("VPLS_CODE", ""), "layerwise/genesis_friction/tasks"))
from mk import mk, MW, ENV
EX = os.path.join(os.environ.get("VPLS_CODE", ""), "layerwise/genesis_friction/extract")
VENC = os.path.join(os.environ.get("GENESIS_CODE", ""), "video_encoder_pipeline/exp_genesis/extract")
FR = os.path.join(os.environ.get("OUTPUT_ROOT", ""), "paper_runs_20261106_layerwise/features/genesis_friction")


def ei2(model, shards, gpu, host, prefix='0_LW'):
    for k in range(shards):
        mk(f'{prefix}_{model}_I-ext-friction-s{k}of{shards}', gpu, host,
           f'{ENV.format(env="diffusion_encoder")}\ncd {EX}\n{MW} {model}-s{k}of{shards} python -I extract_ei2_T.py --model {model} --shard {k}/{shards}',
           f'Genesis friction batch (128 videos), {model} per-frame, ALL blocks, target-mask pooling, fp16 -> T2/features/genesis_friction/{model}_frame/ (shard {k}/{shards})')


def venc(ckpt, shards, gpu, host, prefix='0_LW'):
    for k in range(shards):
        mk(f'{prefix}_{ckpt}_I-ext-friction-s{k}of{shards}', gpu, host,
           f'{ENV.format(env="vjepa_probe")}\ncd {VENC}\n{MW} {ckpt}-s{k}of{shards} python -B extract_genesis.py --ckpt {ckpt} --dataset main --tasks friction --modes ordered --shard {k}/{shards} --out-root {FR}',
           f'Genesis friction batch (128 videos), {ckpt}, all blocks, ordered target pooling -> T2/features/genesis_friction/{ckpt}/main/ (shard {k}/{shards})')


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'main':
        ei2('dinov3_vitl16', 1, 6, 8)
        ei2('vggt_1b', 2, 24, 10)
        mk('0_LW_cosmos25_2b_I-ext-friction-s0of1', 17, 16,
           f'{ENV.format(env="cosmos_probe")}\ncd {EX}\n{MW} cosmos-s0of1 python -I extract_cosmos_T.py --model cosmos25_2b --group e0 --modes ordered --sigmas t671 --shard 0/1',
           'Genesis friction batch (128), Cosmos-Predict2.5-2B post, sigma*=t671 (previous round, val-selected), 28 blocks -> T2/features/genesis_friction/cosmos25_2b/e0\n'
           'GPU/HOST = previous round measurement (13.6 GiB torch); memwatch prints the new peak')
        mk('0_LW_ltx25_22b_I-ext-friction-s0of1', 31, 60,
           f'{ENV.format(env="ltx25_probe")}\ncd {EX}\n{MW} ltx-s0of1 python run_ltx_genesis_T.py --group e0 --modes ordered --sigma selected --shard 0/1 2>&1 | grep -v "leaked\\|nanobind\\|skipped remainder\\|refleaks"',
           'Genesis friction batch (128), LTX-2.5 video stream, sigma*=t671 (selected_sigma_orig.json friction), 48 blocks -> T2/features/genesis_friction/ltx25_22b/e0\n'
           'GPU/HOST = previous round measurement (peak 29.1 GB nvidia-smi, CPU build then move); memwatch prints the new peak')
    elif what == 'venc':
        for ck, sh, g, h in [(a, int(b), int(c), int(d)) for a, b, c, d in (x.split(':') for x in sys.argv[2:])]:
            venc(ck, sh, g, h)
    elif what == 'ei2':
        for ck, sh, g, h in [(a, int(b), int(c), int(d)) for a, b, c, d in (x.split(':') for x in sys.argv[2:])]:
            ei2(ck, sh, g, h)
