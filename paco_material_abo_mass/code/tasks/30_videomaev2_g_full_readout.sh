#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax4 ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/frozen ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/heads/material_paco || exit $?
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/dataset_check.py --model videomaev2_g --store ${OUTPUT_ROOT}/features/videomaev2_g/fbmax4 --results ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/frozen --out-dir ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/dataset
