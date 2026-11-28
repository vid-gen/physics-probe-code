#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax4 ${OUTPUT_ROOT}/results/paco_full_videoprism_l/frozen ${OUTPUT_ROOT}/results/paco_full_videoprism_l/heads/material_paco || exit $?
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/dataset_check.py --model videoprism_l --store ${OUTPUT_ROOT}/features/videoprism_l/fbmax4 --results ${OUTPUT_ROOT}/results/paco_full_videoprism_l/frozen --out-dir ${OUTPUT_ROOT}/results/paco_full_videoprism_l/dataset
