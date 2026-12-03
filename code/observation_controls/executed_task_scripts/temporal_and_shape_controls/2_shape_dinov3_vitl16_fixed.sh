#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-fixed-dinov3_vitl16 python -I q_shape_lw.py --model dinov3_vitl16 --stage fixed
