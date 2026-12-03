#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-refit-dinov3_vitl16-kinematics-box python -I q_shape_lw.py --model dinov3_vitl16 --stage refit --task kinematics --shape box
