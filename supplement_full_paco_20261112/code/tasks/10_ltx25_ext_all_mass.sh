#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 0/2 && extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part 1/2
