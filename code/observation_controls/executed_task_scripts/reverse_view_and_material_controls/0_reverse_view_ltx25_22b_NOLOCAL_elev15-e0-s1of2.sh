#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ltx25_probe
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w33 V_VIEW=elev15 V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh ltx-elev15-e0-s1 python run_ltx_genesis_V.py --group e0 --modes ordered --sigma selected --shard 1/2 2>&1 | grep -v "leaked\|nanobind\|skipped remainder\|refleaks"
