#!/bin/bash
source ${VPLS_CODE}/material_mlp_lastlayer/env.sh
echo $$ > $M/logs/extract_all.pid
ORDER=$(python -c "import sys; sys.path.insert(0,'$MS'); import mlib; print(' '.join(mlib.ORDER))")
for m in $ORDER; do
  [ -f $M/M_FAILED ] && { echo "M_FAILED exists, stopping"; exit 2; }
  if [ -f $FEAT/abo_material/$m/*/DONE ] && [ -f $FEAT/paco_material/$m/*/DONE ]; then
    echo "[$(date +%T)] $m features already present"
  else
    echo "[$(date +%T)] extracting $m"
    $MS/extract_one.sh $m > $M/logs/extract_$m.log 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "extract $m rc=$rc see logs/extract_$m.log" >> $M/M_FAILED; exit 4
    fi
  fi
  python $MS/m1_verify.py --model $m > $M/logs/m1_$m.log 2>&1
  rc=$?
  tail -n 3 $M/logs/m1_$m.log
  if [ $rc -ne 0 ]; then
    echo "feature check $m failed (rc=$rc) see m1/$m.json logs/m1_$m.log" >> $M/M_FAILED; exit 3
  fi
done
date +%F_%T > $M/EXTRACT_ALL_DONE
echo "[$(date +%T)] all extraction + feature checks done"
