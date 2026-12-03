#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
export PYTHONPATH=$C/src
E=$RES/full_fallback
mkdir -p $E/heads $E/lists
V2F_SAVE_HEADS=$E/heads/material_paco run python $HB/readout_wrap.py --valid-from $COVER --valid-col valid_fallback \
    --candidate-keys $K20 --dump-dir $E/lists/main $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models minimax_h3 \
    --features-root $FEAT_ALL --union "${MATERIAL_MASK_DIR}/material_invalid_union_v2.json" --out-root $E/results --log $E/readout_log_material.txt || fin 41
run python $HB/lists_check.py --new $E/lists/main/paco/minimax_h3 --ref $RUN/h3/ref_lists/paco \
    --pred $E/results/material/paco/minimax_h3/predictions.parquet --out $E/lists_check_main.json || fin 43
run python $HB/summarize.py --h3-dir $E/results/material/paco/minimax_h3 --out $E/summary_main || fin 45
fin 0
