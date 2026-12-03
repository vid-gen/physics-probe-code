#!/bin/bash
set -uo pipefail
M=$1; FEAT=$2; OUT=$3; KEYS=$4
ROOT=${DATA_ROOT}; C=${PROBE_REPO}; VC=${SUPP_CODE}/videoenc; V=${OUTPUT_ROOT}/videoenc
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
T=${OMP_NUM_THREADS:-4}; [ "$T" -gt 6 ] && T=6; export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=$C/src CUBLAS_WORKSPACE_CONFIG=:4096:8 \
       VE_FEAT=$FEAT VE_MLP_OUT=$OUT VE_MLP_LOCKS=$V/wd/mlp_locks
mkdir -p $OUT $V/wd/mlp_locks
echo "[run_mlp] model=$M feat=$FEAT out=$OUT keys=$KEYS host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-} $(date '+%F %T')"
cd $VC/material_mlp && python m2_mlp.py units --model $M --ds paco --keys $KEYS; rc=$?
echo "[run_mlp] rc=$rc $(date '+%F %T')"; exit $rc
