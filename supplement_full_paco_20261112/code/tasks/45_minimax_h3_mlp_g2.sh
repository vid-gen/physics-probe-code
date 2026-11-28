#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
export PYTHONPATH=$C/src H3_FALLBACK_VALID=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
E=$RES/full_fallback
SIG=$(python $HB/sel_sigma.py $E/results/material/paco/minimax_h3/selected.json) || fin 40
KEYS=$(python -c "print(','.join(f'L{i}_$SIG' for i in range(21,31)))")
echo "keys = $KEYS"
cd $RUN/h3/mlp && run python m2_mlp.py units --model minimax_h3 --ds paco --keys $KEYS || fin 46
fin 0
