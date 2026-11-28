#!/bin/bash
set -uo pipefail
ENV=$1; MODEL=$2; TASKS=$3; shift 3
ROOT=${DATA_ROOT}
C=${PROBE_REPO}
T=${OUTPUT_ROOT}/paper_runs_20261105
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate $ENV
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} \
       HF_TOKEN_PATH=$HOME/.cache/huggingface/token PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${VPLS_CODE}/single_image_video_encoders/v2f_models:$C/src:${EXTRA_PYTHONPATH:-}
mkdir -p $T/A/wd && cd $T/A/wd
echo "[v2f_extract] env=$ENV model=$MODEL tasks=$TASKS args=$* host=$(hostname) CVD=$CUDA_VISIBLE_DEVICES $(date '+%F %T')"
python $C/scripts/v2_fair/00_extract.py --model $MODEL --task $TASKS --out-root $T/features --num-workers 4 --progress-every 50 "$@"; rc=$?
echo "[v2f_extract] rc=$rc $(date '+%F %T')"
exit $rc
