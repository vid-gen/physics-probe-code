#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w32 V_VIEW=orig V_TASKS=; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh qwen3vl_8b_vis-orig python -B venc_v.py --ckpt qwen3vl_8b_vis --dataset main --tasks mass,friction,kinematics --modes ordered,reverse --out-root ${DATA_ROOT}/reverse_view_and_material_controls/features/genesis_rv/orig/w32/venc
