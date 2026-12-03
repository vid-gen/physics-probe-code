#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
export PYTHONPATH=$C/src
run python $HB/methods_summary.py || fin 61
fin 0
