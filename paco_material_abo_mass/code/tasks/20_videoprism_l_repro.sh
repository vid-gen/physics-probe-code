#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/orig4 ${OUTPUT_ROOT}/results/paco_repro_videoprism_l/frozen - || exit $?
bash ${SUPP_CODE}/videoenc/run_mlp.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/orig4 ${OUTPUT_ROOT}/results/paco_repro_videoprism_l/mlp L07,L14,L21,L28 || exit $?
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/repro_check.py --model videoprism_l --new-frozen ${OUTPUT_ROOT}/results/paco_repro_videoprism_l/frozen --new-mlp ${OUTPUT_ROOT}/results/paco_repro_videoprism_l/mlp --keys L07,L14,L21,L28 --out ${OUTPUT_ROOT}/results/paco_repro_videoprism_l/repro_check.json
