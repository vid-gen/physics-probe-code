#!/bin/bash
set -uo pipefail
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261109_genesis_material/material_readout/readout
python -I m_sens.py --model qwen3vl_8b_vis --cond cylinder --exclude-groups 4,6,12,15,22,23,28,38,41,43,47 --out '${DATA_ROOT}/paper_runs_20261109_genesis_material/results/genesis_material/sensitivity_cylinder_drop11' --self-check

