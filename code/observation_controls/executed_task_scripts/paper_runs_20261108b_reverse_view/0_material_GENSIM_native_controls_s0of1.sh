#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2 || exit $?
[ "$(hostname)" = "${RUN_NODE:-$(hostname)}" ] || { echo "NOT_${RUN_NODE:-}"; exit 3; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export XDG_CACHE_HOME=${DATA_ROOT}/paper_runs_20261109_genesis_material/R/code/../trial/cache PYTHONDONTWRITEBYTECODE=1
export GS_CACHE_FILE_PATH="$XDG_CACHE_HOME/genesis" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/native_controls/01_data && cd ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/native_controls/01_data || exit $?
/usr/bin/time -v python ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/code/gen_material.py --plan ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/plan_native_controls.json --data ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/native_controls/01_data --shard 0/1 --primitive-visual 
