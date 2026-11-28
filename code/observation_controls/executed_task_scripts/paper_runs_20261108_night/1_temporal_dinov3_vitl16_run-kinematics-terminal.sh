#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108_night/temporal_controls/readout
${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh run-dinov3_vitl16-kinematics-terminal python -I genesis_tc.py --model dinov3_vitl16 --stage run --task kinematics --cond terminal
