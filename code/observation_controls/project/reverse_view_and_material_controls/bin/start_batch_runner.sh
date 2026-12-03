#!/usr/bin/env bash
set -uo pipefail
T5=${DATA_ROOT}/reverse_view_and_material_controls
cd $T5/slurm
source ~/miniforge3/etc/profile.d/conda.sh
if [ -z "${GPUMON_DIR:-}" ]; then export GPUMON_DIR=$T5/slurm/gpulogs; source ~/slurm_jobs/gpumon.sh 10; fi
NG=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)
[ "$NG" -lt 1 ] && { echo "[start_batch_runner] no CUDA_VISIBLE_DEVICES"; exit 2; }
NCPU=${SLURM_CPUS_PER_TASK:-22}
MT=$((8*NG)); [ $((NCPU/2)) -lt $MT ] && MT=$((NCPU/2)); [ $MT -lt 1 ] && MT=1
MEMG=$(( ${SLURM_MEM_PER_NODE:-$((220*1024*NG))} / 1024 ))
export PRC_HOST_CAP=$((MEMG*10/11)) PRC_MAX_TASKS=$MT PRC_THREADS=2
export PR_T=$T5 PR_NODE=$(hostname)_j${SLURM_JOB_ID:-nojob}
echo "[start_batch_runner] $(date '+%F %T') node=$PR_NODE cards=$NG cpus=$NCPU mem=${MEMG}G host_cap=$PRC_HOST_CAP max_tasks=$MT"
( while true; do
    python3 $T5/bin/runner.py; rc=$?
    echo "[job] runner exited rc=$rc at $(date '+%F %T')"
    [ $rc -eq 0 ] && break
    sleep 30
  done ) & prun=$!
wait $prun
echo "[start_batch_runner] end $(date '+%F %T')"
