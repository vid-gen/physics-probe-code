#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/mlp_v2f_paco_repro/results/paco_material MM_LOCKS_ROOT=$RES/mlp_v2f_paco_repro
cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys L29_s0.420 || exit 1
python $LC/compare.py mlp_v2f_paco --variant repro
