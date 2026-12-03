#!/bin/bash
D=${OUTPUT_ROOT}; B=${SUPP_CODE}/queue
PY=python3
if [ -f $B/run_local.pid ] && kill -0 "$(cat $B/run_local.pid)" 2>/dev/null; then
  echo "local runner already running pid=$(cat $B/run_local.pid)"; exit 1; fi
export QR_ROOT=$D QR_MODE=local QR_KEY=local_$(hostname)_${SLURM_JOB_ID:-nojob}
export QR_SLOTS=${CUDA_VISIBLE_DEVICES:-0} QR_THREADS_PER_GPU=4 QR_LOCK=$D/locks/local_gpu.lock
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
setsid nohup $PY $B/runner.py > $D/logs/runner_local.stdout 2>&1 < /dev/null &
echo $! > $B/run_local.pid
echo "started local runner pid=$(cat $B/run_local.pid) key=$QR_KEY slot=$QR_SLOTS log=$D/logs/runner_$QR_KEY.log"
