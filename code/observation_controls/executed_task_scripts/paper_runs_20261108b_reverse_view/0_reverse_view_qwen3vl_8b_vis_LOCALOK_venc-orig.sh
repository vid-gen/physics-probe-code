#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/paper_runs_20261108b_reverse_view/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=orig V_TASKS=; ${DATA_ROOT}/paper_runs_20261108b_reverse_view/bin/memwatch.sh qwen3vl_8b_vis-orig python -B venc_v.py --ckpt qwen3vl_8b_vis --dataset main --tasks mass,friction,kinematics --modes ordered,reverse --out-root ${DATA_ROOT}/paper_runs_20261108b_reverse_view/features/genesis_rv/orig/w32/venc
