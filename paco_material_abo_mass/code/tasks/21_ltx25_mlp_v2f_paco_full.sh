#!/bin/bash
set -uo pipefail
source ${SUPP_CODE}/ltx/env.sh
echo "[task] $(basename $0) start $(date "+%F %T") host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-}"
act diffusion_encoder; export PYTHONPATH=$C/src MM_FEAT=$FEAT/all MM_OUT=$RES/mlp_v2f_paco_full/results/paco_material MM_LOCKS_ROOT=$RES/mlp_v2f_paco_full LTX_ZERO_HARD_FALLBACK=max_cover
K=$(python3 -c "import json;print(json.load(open(\"$RES/v2f_paco_full/material/paco/ltx25_22b/selected.json\"))[\"selected_key\"])") || exit 1; echo "selected key $K"
cd $LC/material_mlp && python run_m2.py units --model $M --ds paco --keys $K || exit 1
python $LC/compare.py mlp_v2f_paco --variant full
