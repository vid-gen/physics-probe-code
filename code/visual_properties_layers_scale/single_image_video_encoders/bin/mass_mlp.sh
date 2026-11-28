#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; T=${OUTPUT_ROOT}/paper_runs_20261105
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=${PROBE_REPO}/src CUBLAS_WORKSPACE_CONFIG=:4096:8
cd $T/A/wd && python ${VPLS_CODE}/single_image_video_encoders/bin/mass_mlp_v2f.py --model $1 --fold-shard $2 "${@:3}"
