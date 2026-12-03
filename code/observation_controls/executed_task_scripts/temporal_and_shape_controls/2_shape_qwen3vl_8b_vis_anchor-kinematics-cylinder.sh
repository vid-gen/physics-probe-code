#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-anchor-qwen3vl_8b_vis-kinematics-cylinder python -I q_shape_lw.py --model qwen3vl_8b_vis --stage anchor --task kinematics --shape cylinder
