#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; C=${PROBE_REPO}; T2=${OUTPUT_ROOT}/temporal_and_shape_controls
TASK=$1; M=$2
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
case $TASK in mass) R=abo_mass; SUB=ridge; TAG=ridge; W=mass;; paco) R=paco_material; SUB=frozen; TAG=frozen_R0R1R3; W=material;; *) exit 2;; esac
OUT=$T2/R/res/$R/$M/$SUB; mkdir -p $OUT
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=$C/src V2F_SAVE_HEADS=$T2/R/res/$R/$M/heads/$TAG V2F_SAVE_HEADS_WHICH=$W V2F_SAVE_HEADS_TAG=$TAG
mkdir -p $T2/R/wd && cd $T2/R/wd
/usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python ${VPLS_CODE}/dinov3_scale/bin/run_frozen.py $C/scripts/v2_fair/e_r_run_readout.py --tasks $TASK --models $M \
  --features-root $T2/features --out-root $OUT --log $OUT/readout_log.txt; rc=$?
[ $rc -eq 0 ] && date '+%F %T' > $OUT/LW_DONE
exit $rc
