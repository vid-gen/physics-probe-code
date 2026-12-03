#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
S=$(selected_sigma $RES/v2f_paco_full/material/paco/ltx25_22b/selected.json) || exit 1; echo "full-set selected sigma $S"
act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/lw_paco_full/results/paco_material MM_LOCKS_ROOT=$RES/lw_paco_full LTX_ZERO_HARD_FALLBACK=max_cover
K=$(python3 -c "print(','.join(f'L{l}_s$S' for l in range(41,45)))")
cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys $K
