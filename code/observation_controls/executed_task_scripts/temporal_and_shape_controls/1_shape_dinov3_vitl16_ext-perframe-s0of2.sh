#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
export Q_DATASET=shape; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-dino-s0 python -I q_perframe.py --model dinov3_vitl16 --shard 0/2
