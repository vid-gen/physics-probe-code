#!/bin/bash
T5=${DATA_ROOT}/reverse_view_and_material_controls
Q=$T5/queue
while true; do
  left=0; failed=""
  while read -r t; do
    [ -z "$t" ] && continue
    if [ -e $Q/done/$t.sh ]; then :; elif [ -e $Q/failed/$t.sh ] || [ -e $Q/cancelled/$t.sh ]; then failed="$failed $t"; else left=$((left+1)); fi
  done < $T5/reverse_viewpoint/tasks/ALL_V_TASKS.txt
  [ $left -eq 0 ] && break
  sleep 60
done
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd $T5/reverse_viewpoint/readout && python -I v_summary.py; rc=$?
{ echo "finished $(date '+%F %T') summary_rc=$rc"; echo "failed:$failed"; } > $T5/results/genesis_reverse_viewpoint/V_FINISHED
[ -n "$failed" ] && echo "V tasks failed:$failed" > $T5/results/genesis_reverse_viewpoint/V_SOME_FAILED
rm -f $Q/HOLD_V
echo "HOLD_V removed; failed:$failed"
exit $rc
