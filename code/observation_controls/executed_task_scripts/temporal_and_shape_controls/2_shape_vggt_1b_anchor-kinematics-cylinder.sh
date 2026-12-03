#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-anchor-vggt_1b-kinematics-cylinder python -I q_shape_lw.py --model vggt_1b --stage anchor --task kinematics --shape cylinder
