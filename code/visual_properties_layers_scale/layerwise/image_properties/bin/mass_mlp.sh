#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; T2=${OUTPUT_ROOT}/paper_runs_20261106_layerwise
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=${PROBE_REPO}/src
mkdir -p $T2/H/wd && cd $T2/H/wd
/usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python ${VPLS_CODE}/layerwise/image_properties/bin/mass_mlp_lw.py --model $1 --keys $2 "${@:3}"
