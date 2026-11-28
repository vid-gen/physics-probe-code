#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate v2f_diffusion
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=""
run python $HB/check_store.py --precheck --lw-only --store $STORE_LW --cover $COVER || fin 21
run python $HB/run_b1_fb.py --fallback max_cover --model h3lw:minimax_h3 --task paco_material --parts 16 --worker 0/1 --num-workers 0 \
    --device cpu --out-root $FEAT_LW --positions $LW_POS --progress-every 0 || fin 22
run python $HB/link_store.py --old $STORE_OLD --lw $STORE_LW --all $STORE || fin 23
run python $HB/check_store.py --store $STORE --cover $COVER --out $RUN/h3/logs/store_check.json \
    --smoke $RUN/features/minimax_h3/_smoke/max_cover/paco_material/minimax_h3 $RUN/features/minimax_h3/_smoke/lw/paco_material/minimax_h3 || fin 24
fin 0
