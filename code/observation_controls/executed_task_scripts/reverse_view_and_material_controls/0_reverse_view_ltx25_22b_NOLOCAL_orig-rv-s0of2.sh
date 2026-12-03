#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ltx25_probe
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w33 V_VIEW=orig V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh ltx-orig-rv-s0 python run_ltx_genesis_V.py --group rv --modes reverse --sigma selected --shard 0/2 2>&1 | grep -v "leaked\|nanobind\|skipped remainder\|refleaks"
