#!/bin/bash
set -uo pipefail
M=$1; FEAT=$2; OUT=$3; HEADS=${4:-}; shift 3; [ $# -gt 0 ] && shift; [ "$HEADS" = "-" ] && HEADS=""
ROOT=${DATA_ROOT}; C=${PROBE_REPO}; V=${OUTPUT_ROOT}/videoenc
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
T=${OMP_NUM_THREADS:-4}; [ "$T" -gt 6 ] && T=6; export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=$C/src
if [ -n "$HEADS" ]; then export V2F_SAVE_HEADS=$HEADS V2F_SAVE_HEADS_WHICH=material V2F_SAVE_HEADS_TAG=material_paco; fi
mkdir -p $OUT $V/wd && cd $V/wd
echo "[run_readout] model=$M feat=$FEAT out=$OUT heads=${HEADS:-none} extra=$* host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-} $(date '+%F %T')"
python $C/scripts/v2_fair_wrappers/run_frozen.py $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models $M --features-root $FEAT \
  --out-root $OUT --log $OUT/readout_log_paco_$M.txt "$@"; rc=$?
echo "[run_readout] rc=$rc $(date '+%F %T')"; exit $rc
