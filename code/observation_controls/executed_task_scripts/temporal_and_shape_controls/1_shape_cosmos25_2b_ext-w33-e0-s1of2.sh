#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate cosmos_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/extract
export Q_DATASET=shape Q_WIN=w33; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh qsh-cosmos-e0-s1 python -I q_cosmos.py --model cosmos25_2b --group e0 --modes ordered --sigmas selected --shard 1/2
