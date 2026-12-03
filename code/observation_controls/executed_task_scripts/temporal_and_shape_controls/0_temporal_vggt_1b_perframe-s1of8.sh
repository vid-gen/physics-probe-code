#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh pf-vggt-s1 python -I perframe.py --model vggt_1b --shard 1/8
