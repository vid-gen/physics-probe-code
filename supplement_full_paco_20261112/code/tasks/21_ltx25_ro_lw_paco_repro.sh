#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
extract ltxfb_v2f:all paco_material $FEAT/all --part 0/8 || exit 1
PR=$RES/lw_paco_repro/results/paco_material/ltx25_22b
mkview view_lw_s0.420 paco_material $(lwkeys 0.420) || exit 1
readout paco $FEAT/view_lw_s0.420 $PR/frozen $PR/heads/frozen_R0R1R3 || exit 1
act diffusion_encoder; python $LC/compare.py lw_paco --variant repro
