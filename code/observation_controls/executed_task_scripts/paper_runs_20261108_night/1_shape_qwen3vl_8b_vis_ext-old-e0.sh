#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/extract
${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh qsh-qwen3vl_8b_vis-old python -B q_venc.py --ckpt qwen3vl_8b_vis --dataset qshapeold --modes ordered --out-root ${DATA_ROOT}/paper_runs_20261108_night/features/Q_shape/old/venc_e0
