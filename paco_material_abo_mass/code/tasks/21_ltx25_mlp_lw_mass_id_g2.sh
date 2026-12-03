#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
S=$(selected_sigma $RES/v2f_mass/mass136/ltx25_22b/selected.json) || exit 1; echo "mass selected sigma $S"
export LW_T2=$RES/lw_mass; LR=$RES/lw_mass/results/abo_mass/ltx25_22b
K=$(python3 -c "print(','.join(f'L{l}_s$S' for l in range(17,25)))")
act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd && python $LC/lw/mass_mlp_lw.py --model $M --keys $K --folds in_domain --features-root $FEAT/all --out-root $RES/lw_mass/results/abo_mass
