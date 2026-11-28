#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/readout
python -I q_shape_lw.py --model dinov3_vitl16 --stage anchorcheck
