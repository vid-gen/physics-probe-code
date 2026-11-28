#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2 || exit $?
[ "$(hostname)" = "${RUN_NODE:-$(hostname)}" ] || { echo "NOT_${RUN_NODE:-}"; exit 3; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/cache
export GS_CACHE_FILE_PATH="$XDG_CACHE_HOME/genesis" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
python ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/code/benchmark_material.py --plan ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/plan_benchmark_warmed.json --out ${DATA_ROOT}/paper_runs_20261109_genesis_material/R/trial/benchmark_warmed
