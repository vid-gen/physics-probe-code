#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-vjepa21_vitl-old python -B q_venc.py --ckpt vjepa21_vitl --dataset qshapeold --modes ordered --out-root ${DATA_ROOT}/temporal_and_shape_controls/features/Q_shape/old/venc_e0
