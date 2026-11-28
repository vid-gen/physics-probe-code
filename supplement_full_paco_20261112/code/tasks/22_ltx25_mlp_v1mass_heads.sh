#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
act diffusion_encoder; export PYTHONPATH=$C/src MM1_RESULTS=$RES/mlp_mass_v1 MM1_HEADS=$RES/mlp_mass_v1/heads/mass_mlp MM1_FEAT=$FEAT/all
ls $RES/mlp_mass_v1/ltx25_22b__*/a_summary.json || { echo "a_summary.json missing (shard assembly did not run)"; exit 1; }
cd $RUN/ltx/wd && python $LC/mass_mlp_heads.py --model $M --item full_paco || exit 1
python $LC/compare.py mass_mlp_v1
