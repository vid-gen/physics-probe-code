#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
extract ltxfb_v2f:all paco_material $FEAT/all --part 0/8 || exit 1
mkview view_v2f paco_material $(v2fkeys paco) || exit 1
true
readout paco $FEAT/view_v2f $RES/v2f_paco_repro $RES/v2f_paco_repro/heads/frozen_R0R1R3 || exit 1
act diffusion_encoder; python $LC/compare.py paco_v2f --variant repro
