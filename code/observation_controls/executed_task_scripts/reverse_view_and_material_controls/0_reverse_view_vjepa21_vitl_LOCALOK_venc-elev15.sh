#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=elev15 V_TASKS=; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh vjepa21_vitl-elev15 python -B venc_v.py --ckpt vjepa21_vitl --dataset main --tasks mass,friction,kinematics --modes ordered --out-root ${DATA_ROOT}/reverse_view_and_material_controls/features/genesis_rv/elev15/w32/venc
