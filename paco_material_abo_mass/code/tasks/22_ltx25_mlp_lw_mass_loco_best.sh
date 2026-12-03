#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
export LW_T2=$RES/lw_mass; LR=$RES/lw_mass/results/abo_mass/ltx25_22b
act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd; K=$(python $LC/lw/mass_select_best.py $M) || exit 1; echo "best $K"
python $LC/lw/mass_mlp_lw.py --model $M --keys $K --folds all --features-root $FEAT/all --out-root $RES/lw_mass/results/abo_mass || exit 1
date "+%F %T" > $LR/MLP_FULL_BEST_DONE
