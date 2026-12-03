#!/bin/bash
set -uo pipefail
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/mlp_rerun_check.py --model videoprism_l --rp ${OUTPUT_ROOT}/results/paco_repro_videoprism_l --feat ${OUTPUT_ROOT}/features/videoprism_l/orig4 --last L28
