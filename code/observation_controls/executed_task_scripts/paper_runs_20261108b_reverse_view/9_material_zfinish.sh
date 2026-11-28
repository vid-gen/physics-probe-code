#!/bin/bash
set -uo pipefail
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261109_genesis_material
bash ${DATA_ROOT}/paper_runs_20261109_genesis_material/material_readout/tasks/m_finish.sh ${DATA_ROOT}/paper_runs_20261109_genesis_material/material_readout/tasks/ALL_material_TASKS.txt
