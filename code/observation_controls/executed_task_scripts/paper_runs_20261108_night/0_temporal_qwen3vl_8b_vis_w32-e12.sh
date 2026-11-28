#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/paper_runs_20261108_night/temporal_controls/extract
export P_WIN=w32; ${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh qwen3vl_8b_vis-w32-e12 python -B venc_win.py --ckpt qwen3vl_8b_vis --dataset main --tasks mass,friction,kinematics --modes static,terminal,shuffle --out-root ${DATA_ROOT}/paper_runs_20261108_night/features/genesis_main/w32/venc_e12
