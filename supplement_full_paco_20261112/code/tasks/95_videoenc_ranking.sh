#!/bin/bash
set -uo pipefail
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/ranking.py --out ${OUTPUT_ROOT}/results/paco_videoenc_supplement
