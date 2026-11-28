#!/bin/bash
set -uo pipefail
RUN=${OUTPUT_ROOT}; ROOT=${DATA_ROOT}; C=${PROBE_REPO}
SPEC=$1; NAME=$2; shift 2
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate ltx25_probe
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} \
       HF_TOKEN_PATH=$HOME/.cache/huggingface/token PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${SUPP_CODE}/ltx:$C/src
cd $RUN/ltx/smoke
flock $RUN/locks/local_gpu.lock /usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python $C/scripts/v2_fair/00_extract.py --model ltxfb_v2f:$SPEC \
  --task paco_material --limit 160 --out-root $RUN/ltx/smoke/$NAME --num-workers 2 --progress-every 5 --positions "$@"
