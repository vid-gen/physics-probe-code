#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108b_reverse_view/reverse_viewpoint/readout
${DATA_ROOT}/paper_runs_20261108b_reverse_view/bin/memwatch.sh run-dinov3_vitl16-kinematics-reverse python -I v_tc.py --model dinov3_vitl16 --stage run --task kinematics --cond reverse
