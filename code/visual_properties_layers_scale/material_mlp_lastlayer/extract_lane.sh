#!/bin/bash
source ${VPLS_CODE}/material_mlp_lastlayer/env.sh
lane=$1; shift
echo $$ > $M/logs/lane_$lane.pid
rm -f $M/logs/LANE_${lane}_DONE
while [ $# -gt 0 ]; do
  m=$1; shift
  if [ "$m" = "--wait-file" ]; then
    f=$1; shift; echo "[$(date +%T)] waiting for $f"
    while [ ! -f "$f" ]; do [ -f $M/M_FAILED ] && exit 2; sleep 20; done
    continue
  fi
  [ -f $M/M_FAILED ] && { echo "M_FAILED exists, stopping"; exit 2; }
  if ls $FEAT/abo_material/$m/*/DONE >/dev/null 2>&1 && ls $FEAT/paco_material/$m/*/DONE >/dev/null 2>&1; then
    echo "[$(date +%T)] $m features already present"
  else
    echo "[$(date +%T)] extracting $m"
    $MS/extract_one.sh $m >> $M/logs/extract_$m.log 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "extract $m rc=$rc see logs/extract_$m.log" >> $M/M_FAILED; exit 4; fi
    echo "[$(date +%T)] extraction of $m done"
  fi
  OMP_NUM_THREADS=2 python $MS/m1_verify.py --model $m > $M/logs/m1_$m.log 2>&1
  rc=$?
  grep "^\[M1\]" $M/logs/m1_$m.log | tail -n 1
  if [ $rc -ne 0 ]; then echo "feature check $m failed (rc=$rc) see m1/$m.json logs/m1_$m.log" >> $M/M_FAILED; exit 3; fi
done
date +%F_%T > $M/logs/LANE_${lane}_DONE
echo "[$(date +%T)] lane $lane done"
