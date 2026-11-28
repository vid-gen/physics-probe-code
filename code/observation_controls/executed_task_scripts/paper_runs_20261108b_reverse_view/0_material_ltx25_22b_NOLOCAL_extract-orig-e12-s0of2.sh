#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ltx25_probe
cd ${DATA_ROOT}/paper_runs_20261109_genesis_material/material_readout/extract
export M_SET=orig M_WIN=w33; ${DATA_ROOT}/paper_runs_20261108b_reverse_view/bin/memwatch.sh 0_material_ltx25_22b_NOLOCAL_extract-orig-e12-s0of2 python run_ltx_genesis_M.py --group e12 --modes static,terminal,shuffle --sigma selected --shard 0/2
