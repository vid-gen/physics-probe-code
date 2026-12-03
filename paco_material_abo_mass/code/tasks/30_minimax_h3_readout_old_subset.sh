#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
export PYTHONPATH=$C/src
E=$RES/old_subset_repro
mkdir -p $E/heads $E/lists
V2F_SAVE_HEADS=$E/heads/material_paco run python $HB/readout_wrap.py --naflex --candidate-keys $K20 --dump-dir $E/lists/main \
    $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models minimax_h3 --features-root $FEAT_ALL \
    --union "${MATERIAL_MASK_DIR}/material_invalid_union_v2.json" --out-root $E/results --log $E/readout_log_material.txt || fin 31
V2F_SAVE_HEADS=$E/heads/material_paco_valid4 run python $HB/readout_wrap.py --naflex --candidate-keys $K20 --dump-dir $E/lists/valid4 \
    $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models minimax_h3 --features-root $FEAT_ALL \
    --union "${MATERIAL_MASK_DIR}/material_invalid_union_v2_valid4.json" --min-hard 4 --final-readouts R3 --out-root $E/results/valid4 --log $E/readout_log_material_valid4.txt || fin 32
run python $HB/compare_old.py --new $E/results/material/paco/minimax_h3 --old $OLD/material/paco/minimax_h3 \
    --out $E/compare_old_main.json || fin 33
run python $HB/compare_old.py --new $E/results/valid4/material/paco/minimax_h3 --old $OLD/valid4/material/paco/minimax_h3 \
    --out $E/compare_old_valid4.json || fin 34
run python $HB/summarize.py --naflex --h3-dir $E/results/material/paco/minimax_h3 --out $E/summary_main || fin 35
run python $HB/summarize.py --naflex --valid4 --h3-dir $E/results/valid4/material/paco/minimax_h3 --out $E/summary_valid4 || fin 36
fin 0
