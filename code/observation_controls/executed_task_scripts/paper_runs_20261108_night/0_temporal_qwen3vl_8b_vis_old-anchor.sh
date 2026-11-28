#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/paper_runs_20261108_night/temporal_controls/extract
export P_WIN=old; ${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh qwen3vl_8b_vis-old python -B venc_win.py --ckpt qwen3vl_8b_vis --dataset main --tasks mass,friction,kinematics,rotation --modes ordered,static,terminal,shuffle --out-root ${DATA_ROOT}/paper_runs_20261108_night/features/genesis_main/old/venc
