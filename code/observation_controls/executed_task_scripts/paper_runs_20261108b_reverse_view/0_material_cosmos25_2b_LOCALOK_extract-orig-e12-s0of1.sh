#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate cosmos_probe
cd ${DATA_ROOT}/paper_runs_20261109_genesis_material/material_readout/extract
export M_SET=orig M_WIN=w33; ${DATA_ROOT}/paper_runs_20261108b_reverse_view/bin/memwatch.sh 0_material_cosmos25_2b_LOCALOK_extract-orig-e12-s0of1 python -I extract_cosmos_M.py --model cosmos25_2b --group e12 --modes static,terminal,shuffle --sigmas selected --shard 0/1
