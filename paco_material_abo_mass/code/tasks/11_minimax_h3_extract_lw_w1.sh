#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate v2f_diffusion
export PYTHONPATH=src
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
run python $HB/run_b1_fb.py --fallback max_cover --model h3lw:minimax_h3 --task paco_material --parts 16 --worker 1/4 --num-workers $NW \
    --device cuda:0 --out-root $FEAT_LW --positions $LW_POS --progress-every 20 --report $RUN/h3/logs/extract_lw_w1.report.json || fin 11
fin 0
