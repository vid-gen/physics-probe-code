#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh run-qwen3vl_8b_vis-kinematics-terminal python -I genesis_tc.py --model qwen3vl_8b_vis --stage run --task kinematics --cond terminal
