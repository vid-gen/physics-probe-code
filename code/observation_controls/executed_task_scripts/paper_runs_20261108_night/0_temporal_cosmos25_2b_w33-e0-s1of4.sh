#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate cosmos_probe
cd ${DATA_ROOT}/paper_runs_20261108_night/temporal_controls/extract
export P_WIN=w33; ${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh cosmos-w33-e0-s1 python -I extract_cosmos_P.py --model cosmos25_2b --group e0 --modes ordered --sigmas selected --shard 1/4
