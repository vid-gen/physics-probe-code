#!/usr/bin/env bash
#SBATCH --job-name=pr1108b-revview
#SBATCH --partition=batch
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=88
#SBATCH --mem=880G
#SBATCH --time=1-00:00:00
#SBATCH --output=${DATA_ROOT}/reverse_view_and_material_controls/slurm/slurm-%x-%j.out
#SBATCH --error=${DATA_ROOT}/reverse_view_and_material_controls/slurm/slurm-%x-%j.err
set -uo pipefail
T5=${DATA_ROOT}/reverse_view_and_material_controls
cd $T5/slurm
source ~/miniforge3/etc/profile.d/conda.sh
echo "host=$(hostname) job=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?} start=$(date '+%F %T')"
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv
export GPUMON_DIR=$T5/slurm/gpulogs
source ~/slurm_jobs/gpumon.sh 10

READY=$T5/queue/READY
START=$T5/bin/start_batch_runner.sh
MAXWAIT=$((3*3600)); waited=0
until [ -e "$READY" ] && [ -e "$START" ]; do
  if [ $waited -ge $MAXWAIT ]; then
    echo "[job] TIMEOUT after ${waited}s at $(date '+%F %T'): READY exists=$([ -e "$READY" ] && echo yes || echo no), start_batch_runner.sh exists=$([ -e "$START" ] && echo yes || echo no). Exiting so the 4 GPUs are not held idle."
    exit 3
  fi
  sleep 30; waited=$((waited+30))
done
echo "[job] READY + start_batch_runner.sh found after ${waited}s at $(date '+%F %T'); launching runner"

export T5
bash "$START" & prun=$!
wait $prun; rc=$?
echo "[job] start_batch_runner.sh exited rc=$rc at $(date '+%F %T')"
echo "job end $(date '+%F %T')"
exit $rc
