#!/bin/bash
set -uo pipefail
RUN=${OUTPUT_ROOT}
T=$RUN/features/ltx25_22b; RES=$RUN/results/ltx25_22b; LOG=$RUN/ltx/deletion_log.txt
[ -f $RES/ALL_OK ] || { echo "ALL_OK missing -> keep features"; exit 1; }
[ -L $T ] && { echo "refuse: symlink"; exit 1; }
real=$(realpath -e $T) || { echo "nothing to delete"; exit 0; }
[ "$real" = "$RUN/features/ltx25_22b" ] || { echo "refuse: $real"; exit 1; }
if find $T \( -name "*.safetensors" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.bin" \) | grep -q .; then echo "refuse: weight-like files"; exit 1; fi
B=$(du -sb $T | cut -f1); N=$(find $T -type f | wc -l)
rm -rf --one-file-system "$T"; rc=$?
echo -e "$(date '+%F %T')\tDELETED rc=$rc\t$T\tbytes=$B files=$N\tmarker=$RES/ALL_OK\t$(hostname)" >> $LOG
exit $rc
