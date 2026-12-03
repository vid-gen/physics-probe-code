#!/bin/bash
set -uo pipefail
ROOT=${DATA_ROOT}; T2=${OUTPUT_ROOT}/temporal_and_shape_controls
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT PYTHONPATH=${PROBE_REPO}/src
mkdir -p $T2/R/wd && cd $T2/R/wd
/usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python ${VPLS_CODE}/dinov3_scale/bin/mass_mlp_lw.py --model $1 --keys $2 "${@:3}"
