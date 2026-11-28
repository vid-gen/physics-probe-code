#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; C=${PROBE_REPO}; T=${OUTPUT_ROOT}/paper_runs_20261105
ITEM=$1; TASK=$2; MODELS=$3; shift 3
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
case $TASK in mass) TAG=single_frame_mass; W=mass;; abo) TAG=material_abo; W=material;; paco) TAG=material_paco; W=material;; esac
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=$C/src V2F_SAVE_HEADS=$T/results/$ITEM/heads/$TAG V2F_SAVE_HEADS_WHICH=$W V2F_SAVE_HEADS_TAG=$TAG
OUT=$T/results/single_image_heads_rerun/$ITEM; mkdir -p $OUT; cd $T/A/wd
EXTRA=""; [ $TASK = mass ] && EXTRA="--loco-selected-only"
python ${VPLS_CODE}/single_image_video_encoders/bin/run_frozen.py $C/scripts/v2_fair/e_r_run_readout.py --tasks $TASK --models $MODELS --features-root $T/features \
  --out-root $OUT --log $OUT/log_${TASK}_$(echo $MODELS | tr , _ | cut -c1-60).txt $EXTRA "$@" || exit $?
python ${VPLS_CODE}/single_image_video_encoders/bin/heads_check.py --item $ITEM --task $TASK --models $MODELS
