#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
extract ltxfb_v2f:all paco_material $FEAT/all --part 0/8 || exit 1
mkview view_v2f paco_material $(v2fkeys paco) || exit 1
export LTX_ZERO_HARD_FALLBACK=max_cover LTX_FB_REPORT=$RES/v2f_paco_full/fallback
readout paco $FEAT/view_v2f $RES/v2f_paco_full $RES/v2f_paco_full/heads/frozen_R0R1R3 || exit 1
act diffusion_encoder; python $LC/compare.py paco_v2f --variant full
