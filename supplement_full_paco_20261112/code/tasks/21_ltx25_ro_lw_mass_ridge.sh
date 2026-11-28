#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
S=$(selected_sigma $RES/v2f_mass/mass136/ltx25_22b/selected.json) || exit 1; echo "mass selected sigma $S"
export LW_T2=$RES/lw_mass; LR=$RES/lw_mass/results/abo_mass/ltx25_22b
mkview view_lw_s$S mass136 $(lwkeys $S) || exit 1
readout mass $FEAT/view_lw_s$S $LR/ridge $LR/heads/ridge || exit 1
act diffusion_encoder; python $LC/compare.py lw_mass_ridge
