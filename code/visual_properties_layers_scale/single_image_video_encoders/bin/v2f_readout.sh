#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; C=${PROBE_REPO}; T=${OUTPUT_ROOT}/paper_runs_20261105
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=$C/src
OUT=${OUT_ROOT:-$T/results/single_image_v2f}; mkdir -p $OUT; cd $T/A/wd 2>/dev/null || { mkdir -p $T/A/wd; cd $T/A/wd; }
python ${VPLS_CODE}/single_image_video_encoders/bin/run_frozen.py $C/scripts/v2_fair/e_r_run_readout.py --tasks $1 --models $2 --features-root $T/features \
  --out-root $OUT --log $OUT/readout_log_$(echo $1 | tr , _)_$(echo $2 | tr , _ | cut -c1-60).txt "${@:3}"
