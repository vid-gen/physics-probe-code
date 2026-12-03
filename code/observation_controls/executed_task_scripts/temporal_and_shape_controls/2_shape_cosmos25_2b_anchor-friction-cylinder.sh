#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/readout
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-anchor-cosmos25_2b-friction-cylinder python -I q_shape_lw.py --model cosmos25_2b --stage anchor --task friction --shape cylinder
