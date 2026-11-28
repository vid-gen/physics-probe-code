#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=${PROBE_REPO}/src
cd ${OUTPUT_ROOT}/paper_runs_20261105/A/wd && python ${VPLS_CODE}/single_image_video_encoders/bin/shuffle_mass.py --models $1 --seeds ${2:-0,1,2,3,4}
