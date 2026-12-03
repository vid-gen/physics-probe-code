#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate cosmos_probe
cd ${DATA_ROOT}/temporal_and_shape_controls/temporal_controls/extract
export P_WIN=w33 P_TASKS=mass,friction,kinematics; ${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh cosmos-w33-e12-s0 python -I extract_cosmos_P.py --model cosmos25_2b --group e12 --modes static,terminal,shuffle --sigmas selected --shard 0/3
