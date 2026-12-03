#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh run-vggt_1b-kinematics-terminal python -I genesis_tc.py --model vggt_1b --stage run --task kinematics --cond terminal
