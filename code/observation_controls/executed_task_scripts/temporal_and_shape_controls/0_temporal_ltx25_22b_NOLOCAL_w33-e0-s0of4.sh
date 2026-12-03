#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ltx25_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
export P_WIN=w33; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh ltx-w33-e0-s0 python run_ltx_genesis_P.py --group e0 --modes ordered --sigma selected --shard 0/4 2>&1 | grep -v "leaked\|nanobind\|skipped remainder\|refleaks"
