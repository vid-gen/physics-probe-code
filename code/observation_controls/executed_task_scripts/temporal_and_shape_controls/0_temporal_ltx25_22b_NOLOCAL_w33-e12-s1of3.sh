#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ltx25_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
export P_WIN=w33 P_TASKS=mass,friction,kinematics; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh ltx-w33-e12-s1 python run_ltx_genesis_P.py --group e12 --modes static,terminal,shuffle --sigma selected --shard 1/3 2>&1 | grep -v "leaked\|nanobind\|skipped remainder\|refleaks"
