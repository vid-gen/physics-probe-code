#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 0/2 || exit 1
mkview view_v2f mass136 $(v2fkeys mass) || exit 1
readout mass $FEAT/view_v2f $RES/v2f_mass $RES/v2f_mass/heads/frozen_mass || exit 1
act diffusion_encoder; python $LC/compare.py mass_v2f
