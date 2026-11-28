#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/readout
${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh qsh-anchor-dinov3_vitl16-kinematics-cylinder python -I q_shape_lw.py --model dinov3_vitl16 --stage anchor --task kinematics --shape cylinder
