#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/orig4 ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g/frozen - || exit $?
bash ${SUPP_CODE}/videoenc/run_mlp.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/orig4 ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g/mlp L10,L20,L30,L40 || exit $?
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd ${OUTPUT_ROOT}/videoenc/wd
python ${SUPP_CODE}/videoenc/repro_check.py --model videomaev2_g --new-frozen ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g/frozen --new-mlp ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g/mlp --keys L10,L20,L30,L40 --out ${OUTPUT_ROOT}/results/paco_repro_videomaev2_g/repro_check.json
