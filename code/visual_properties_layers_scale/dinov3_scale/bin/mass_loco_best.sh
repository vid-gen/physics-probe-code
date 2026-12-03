#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; T2=${OUTPUT_ROOT}/temporal_and_shape_controls
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
K=$(python ${VPLS_CODE}/dinov3_scale/bin/mass_select_best.py $1) || exit 1
echo "[loco_best] $1 best key $K"
bash ${VPLS_CODE}/dinov3_scale/bin/mass_mlp.sh $1 $K --folds all || exit 1
date '+%F %T' > $T2/R/res/abo_mass/$1/MLP_FULL_BEST_DONE
