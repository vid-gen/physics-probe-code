#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/readout
${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh run-cosmos25_2b-kinematics-reverse python -I v_tc.py --model cosmos25_2b --stage run --task kinematics --cond reverse
