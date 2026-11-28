#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; T2=${OUTPUT_ROOT}/paper_runs_20261106_layerwise
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=${PROBE_REPO}/src CUBLAS_WORKSPACE_CONFIG=:4096:8
cd ${VPLS_CODE}/layerwise/image_properties/material_mlp && /usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python m2_mlp.py units --model $1 --ds paco --keys $2
