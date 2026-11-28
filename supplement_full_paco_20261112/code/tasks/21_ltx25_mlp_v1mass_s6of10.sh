#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
act diffusion_encoder; export PYTHONPATH=$C/src; cd $RUN/ltx/wd && python $LC/mass_mlp_v2f.py --model $M --features-root $FEAT/all --ridge-root $RES/v2f_mass --out-root $RES/mlp_mass_v1 --fold-shard 6/10
