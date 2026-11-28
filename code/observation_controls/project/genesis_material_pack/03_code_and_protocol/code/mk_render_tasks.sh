#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 5 ]]; then
  echo 'usage: mk_render_tasks.sh QUEUE_ROOT PLAN DATA SHARDS TAG [GPU_GB=3] [HOST_GB=4] [generator arguments...]' >&2
  exit 2
fi
queue_root=$1; plan=$2; data=$3; shards=$4; tag=$5
gpu=${6:-3}; host=${7:-4}
if [[ $# -ge 7 ]]; then shift 7; else shift "$#"; fi
[[ "$shards" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$queue_root/bin/mktask.sh" && -f "$plan" ]] || exit 2
for ((k=0;k<shards;k++)); do
  name="0_GMAT_GENSIM_${tag}_s${k}of${shards}"
  printf -v invocation '%q ' python "$code/gen_material.py" --plan "$plan" --data "$data" --shard "$k/$shards" "$@"
  printf -v workdir '%q' "$data"
  printf -v cache_root '%q' "$code/../trial/cache"
  cmd='source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2 || exit $?'
  cmd+=$'\n[ "$(hostname)" = "${RUN_NODE:-$(hostname)}" ] || { echo "NOT_${RUN_NODE:-}"; exit 3; }'
  cmd+=$'\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2'
  cmd+=$'\n'"export XDG_CACHE_HOME=$cache_root PYTHONDONTWRITEBYTECODE=1"
  cmd+=$'\nexport GS_CACHE_FILE_PATH="$XDG_CACHE_HOME/genesis" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"'
  cmd+=$'\n'"mkdir -p $workdir && cd $workdir || exit "'$?'
  cmd+=$'\n'"/usr/bin/time -v $invocation"
  bash "$queue_root/bin/mktask.sh" Y "$name" "$gpu" "$host" "" "$cmd"
done
