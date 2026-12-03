#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=orig V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh revchk-vggt python -I perframe_v.py --model vggt_1b --shard 0/3 --reverse-check 4
