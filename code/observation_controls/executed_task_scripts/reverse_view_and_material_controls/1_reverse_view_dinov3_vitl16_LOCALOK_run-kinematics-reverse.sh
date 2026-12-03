#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/readout
${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh run-dinov3_vitl16-kinematics-reverse python -I v_tc.py --model dinov3_vitl16 --stage run --task kinematics --cond reverse
