#!/bin/bash
set -uo pipefail
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/mlp_rerun_check.py --model videomaev2_g --rp ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g --feat ${OUTPUT_ROOT}/features/videomaev2_g/orig4 --last L40
