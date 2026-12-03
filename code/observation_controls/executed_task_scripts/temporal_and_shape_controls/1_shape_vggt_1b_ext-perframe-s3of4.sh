#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
export Q_DATASET=shape; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-vggt-s3 python -I q_perframe.py --model vggt_1b --shard 3/4
