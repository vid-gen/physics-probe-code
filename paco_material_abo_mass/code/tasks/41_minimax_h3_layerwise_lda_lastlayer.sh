#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
export PYTHONPATH=$C/src
E=$RES/full_fallback
SIG=$(python $HB/sel_sigma.py $E/results/material/paco/minimax_h3/selected.json) || fin 40
echo "selected sigma tag = $SIG"; echo $SIG > $E/layerwise_sigma.txt
KLW=$(python -c "print(','.join(f'L{i}_$SIG' for i in range(1,51)))")
V2F_SAVE_HEADS=$E/layerwise/heads/frozen_R0R1R3 V2F_SAVE_HEADS_WHICH=material V2F_SAVE_HEADS_TAG=frozen_R0R1R3 \
  run python $HB/readout_wrap.py --valid-from $COVER --valid-col valid_fallback --candidate-keys $KLW \
    $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models minimax_h3 --features-root $FEAT_ALL --union "${MATERIAL_MASK_DIR}/material_invalid_union_v2.json" \
    --out-root $E/layerwise/frozen --log $E/layerwise/frozen_readout_log.txt || fin 41
V2F_SAVE_HEADS=$E/last_layer/heads/frozen_R0R1R3 V2F_SAVE_HEADS_WHICH=material V2F_SAVE_HEADS_TAG=frozen_R0R1R3 \
  run python $HB/readout_wrap.py --valid-from $COVER --valid-col valid_fallback --candidate-keys L50_$SIG \
    $C/scripts/v2_fair/e_r_run_readout.py --tasks paco --models minimax_h3 --features-root $FEAT_ALL --union "${MATERIAL_MASK_DIR}/material_invalid_union_v2.json" \
    --out-root $E/last_layer/frozen --log $E/last_layer/frozen_readout_log.txt || fin 42
fin 0
