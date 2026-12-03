#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/readout
${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh fixed-cosmos25_2b-kinematics python -I v_tc.py --model cosmos25_2b --stage fixed --task kinematics
