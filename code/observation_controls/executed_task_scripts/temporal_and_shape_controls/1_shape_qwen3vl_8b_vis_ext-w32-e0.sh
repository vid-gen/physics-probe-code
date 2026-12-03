#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-qwen3vl_8b_vis-e0 python -B q_venc.py --ckpt qwen3vl_8b_vis --dataset qshape --modes ordered --out-root ${DATA_ROOT}/temporal_and_shape_controls/features/Q_shape/w32/venc_e0
