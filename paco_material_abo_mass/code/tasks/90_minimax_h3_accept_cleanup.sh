#!/bin/bash
source ${SUPP_CODE}/minimax_h3/bin/_task_hdr.inc
conda activate diffusion_encoder
run python $HB/accept_auto.py > $RUN/h3/logs/accept_auto.txt 2>&1; rc=$?
cat $RUN/h3/logs/accept_auto.txt
[ $rc -eq 0 ] || { echo "automatic acceptance failed: keeping features $RUN/features/minimax_h3"; fin 51; }
du -sh $RUN/features/minimax_h3 2>/dev/null
case "$RUN/features/minimax_h3" in
  $RUN/features/minimax_h3) rm -rf --one-file-system "$RUN/features/minimax_h3" && echo "deleted $RUN/features/minimax_h3" ;;
esac
date '+%F %T' > $RUN/h3/logs/FEATURES_DELETED
fin 0
