#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
S=$(selected_sigma $RES/v2f_paco_full/material/paco/ltx25_22b/selected.json) || exit 1; echo "full-set selected sigma $S"
export LTX_ZERO_HARD_FALLBACK=max_cover LTX_FB_REPORT=$RES/lw_paco_full/fallback; PR=$RES/lw_paco_full/results/paco_material/ltx25_22b
echo "$S" > $RES/lw_paco_full_SIGMA
mkview view_lw_s$S paco_material $(lwkeys $S) || exit 1
readout paco $FEAT/view_lw_s$S $PR/frozen $PR/heads/frozen_R0R1R3 || exit 1
act diffusion_encoder; python $LC/compare.py lw_paco --variant full || exit 1
if [ "$S" != 0.420 ]; then echo "sigma differs from the previous round: extra full-set LDA/logistic/cosine readout at 0.420 for continuity"; export LTX_FB_REPORT=$RES/lw_paco_full_s0.420/fallback; PR2=$RES/lw_paco_full_s0.420/results/paco_material/ltx25_22b; mkview view_lw_s0.420 paco_material $(lwkeys 0.420) || exit 1; readout paco $FEAT/view_lw_s0.420 $PR2/frozen $PR2/heads/frozen_R0R1R3 || exit 1; fi
