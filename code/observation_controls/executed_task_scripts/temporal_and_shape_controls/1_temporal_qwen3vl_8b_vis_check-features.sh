#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/readout
python -I check_feats.py qwen3vl_8b_vis
