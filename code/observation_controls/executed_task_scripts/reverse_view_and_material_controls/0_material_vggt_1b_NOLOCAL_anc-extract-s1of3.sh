#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate diffusion_encoder
cd ${DATA_ROOT}/genesis_material_readouts/material_readout/extract
export M_SET=anchor_friction M_WIN=w32; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh 0_material_vggt_1b_NOLOCAL_anc-extract-s1of3 python -I perframe_m.py --model vggt_1b --shard 1/3
