#!/bin/bash
T4=${DATA_ROOT}/temporal_and_shape_controls
export PR_T=$T4 PR_MODE=interactive PR_NODE=$(hostname)_interactive PR_SLURM_JOB_ID=${SLURM_JOB_ID}
setsid nohup python3 $T4/bin/runner.py > $T4/logs/runner_interactive.stdout 2>&1 < /dev/null &
echo $! > $T4/bin/runner_interactive.pid
echo "started pid $(cat $T4/bin/runner_interactive.pid) job=$SLURM_JOB_ID"
