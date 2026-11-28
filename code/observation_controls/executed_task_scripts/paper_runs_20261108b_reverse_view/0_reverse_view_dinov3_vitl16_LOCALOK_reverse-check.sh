#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108b_reverse_view/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=orig V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/paper_runs_20261108b_reverse_view/bin/memwatch.sh revchk-dinov3 python -I perframe_v.py --model dinov3_vitl16 --shard 0/1 --reverse-check 6
