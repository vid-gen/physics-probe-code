#!/bin/bash
if [ "$(hostname)" = "${RUN_NODE:-$(hostname)}" ]; then exec "$@"; fi
H=$(dirname "$(readlink -f "$0")")
for J in $(cat $H/render_jobs.txt) $(env -i PATH=/usr/bin:/bin squeue -h -u <user> -t R -o "%i %N" 2>/dev/null | awk '$2=="<node>"{print $1}'); do
  echo "[render] $(hostname) -> try srun --jobid $J"
  env -u SLURM_CPU_BIND -u SLURM_CPU_BIND_LIST -u SLURM_CPU_BIND_TYPE -u SLURM_CPU_BIND_VERBOSE -u SLURM_JOB_ID -u SLURM_JOBID \
    srun --jobid=$J --overlap --mem=0 --cpu-bind=none -n1 bash -c '[ "$(hostname)" = "${RUN_NODE:-$(hostname)}" ]' 2>/dev/null || continue
  exec env -u SLURM_CPU_BIND -u SLURM_CPU_BIND_LIST -u SLURM_CPU_BIND_TYPE -u SLURM_CPU_BIND_VERBOSE -u SLURM_JOB_ID -u SLURM_JOBID \
    srun --jobid=$J --overlap --mem=0 --cpu-bind=none -n1 --export=ALL,CUDA_VISIBLE_DEVICES=0,OMP_NUM_THREADS=2 "$@"
done
echo "[render] no usable job on <node>"; exit 75
