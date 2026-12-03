#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
export P_WIN=old; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh vjepa21_vitl-old python -B venc_win.py --ckpt vjepa21_vitl --dataset main --tasks mass,friction,kinematics,rotation --modes ordered,static,terminal,shuffle --out-root ${DATA_ROOT}/temporal_and_shape_controls/features/genesis_main/old/venc
