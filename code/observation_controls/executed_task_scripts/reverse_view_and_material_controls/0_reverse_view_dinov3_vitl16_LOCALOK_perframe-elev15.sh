#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=elev15 V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh pf-dinov3-elev15 python -I perframe_v.py --model dinov3_vitl16 --shard 0/1
