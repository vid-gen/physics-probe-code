#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh pf-dinov3-s2 python -I perframe.py --model dinov3_vitl16 --shard 2/3
