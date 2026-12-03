#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
export P_WIN=w32; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh vjepa21_vitl-w32-e0 python -B venc_win.py --ckpt vjepa21_vitl --dataset main --modes ordered --out-root ${DATA_ROOT}/temporal_and_shape_controls/features/genesis_main/w32/venc_e0
