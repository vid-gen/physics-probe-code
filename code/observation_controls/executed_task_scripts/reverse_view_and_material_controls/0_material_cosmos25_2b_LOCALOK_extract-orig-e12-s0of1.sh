#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate cosmos_probe
cd ${DATA_ROOT}/genesis_material_readouts/material_readout/extract
export M_SET=orig M_WIN=w33; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh 0_material_cosmos25_2b_LOCALOK_extract-orig-e12-s0of1 python -I extract_cosmos_M.py --model cosmos25_2b --group e12 --modes static,terminal,shuffle --sigmas selected --shard 0/1
