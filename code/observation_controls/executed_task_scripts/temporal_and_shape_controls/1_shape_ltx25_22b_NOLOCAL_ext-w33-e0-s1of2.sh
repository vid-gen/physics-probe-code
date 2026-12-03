#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ltx25_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
export Q_DATASET=shape Q_WIN=w33; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-ltx-e0-s1 python q_ltx.py --group e0 --modes ordered --sigma selected --shard 1/2 2>&1 | grep -v 'leaked\|nanobind\|skipped remainder\|refleaks'
