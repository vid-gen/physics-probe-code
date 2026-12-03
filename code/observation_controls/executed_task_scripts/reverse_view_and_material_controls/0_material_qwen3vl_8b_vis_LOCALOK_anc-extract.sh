#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate vjepa_probe
cd ${DATA_ROOT}/genesis_material_readouts/material_readout/extract
export M_SET=anchor_friction M_WIN=w32; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh 0_material_qwen3vl_8b_vis_LOCALOK_anc-extract python -B venc_m.py --ckpt qwen3vl_8b_vis --dataset main --tasks friction --modes ordered --shard 0/1 --out-root ${DATA_ROOT}/genesis_material_readouts/features/genesis_mat/anchor_friction/w32/venc
