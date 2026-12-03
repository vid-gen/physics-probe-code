#!/usr/bin/env bash
#SBATCH --job-name=pr1108night
#SBATCH --partition=batch
#SBATCH --time=20:00:00
#SBATCH --output=${DATA_ROOT}/temporal_and_shape_controls/slurm/slurm-%x-%j.out
#SBATCH --error=${DATA_ROOT}/temporal_and_shape_controls/slurm/slurm-%x-%j.err
set -uo pipefail
T4=${DATA_ROOT}/temporal_and_shape_controls
cd $T4/slurm
source ~/miniforge3/etc/profile.d/conda.sh
echo "host=$(hostname) job=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES cpus=$SLURM_CPUS_PER_TASK mem=${SLURM_MEM_PER_NODE:-?} start=$(date '+%F %T')"
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv
export GPUMON_DIR=$T4/slurm/gpulogs
source ~/slurm_jobs/gpumon.sh 10
NG=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
NCPU=${SLURM_CPUS_PER_TASK:-22}
MT=$((8*NG)); [ $((NCPU/2)) -lt $MT ] && MT=$((NCPU/2)); [ $MT -lt 1 ] && MT=1
MEMG=$(( ${SLURM_MEM_PER_NODE:-$((220*1024*NG))} / 1024 ))
export PRC_HOST_CAP=$((MEMG*10/11)) PRC_MAX_TASKS=$MT PRC_THREADS=2
export PR_T=$T4 PR_NODE=$(hostname)_j$SLURM_JOB_ID
( while true; do
    python3 $T4/bin/runner.py; rc=$?
    echo "[job] runner exited rc=$rc at $(date '+%F %T')"
    [ $rc -eq 0 ] && break
    sleep 30
  done ) & prun=$!
wait $prun
echo "job end $(date '+%F %T')"
