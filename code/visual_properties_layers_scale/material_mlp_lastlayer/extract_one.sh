#!/bin/bash
source ${VPLS_CODE}/material_mlp_lastlayer/env.sh
export OMP_NUM_THREADS=${EXT_OMP:-2} MKL_NUM_THREADS=${EXT_OMP:-2}
m=$1
while pgrep -f "00_extract.py --model $m " > /dev/null; do sleep 15; done
last=$(python -c "from mass_probe.v2_fair import registry; print(registry.get_spec('$m').positions[-1])")
cd $M
python $C/scripts/v2_fair/00_extract.py --model $m --task abo_material paco_material --positions $last \
  --out-root $FEAT --num-workers ${EXT_NW:-3} --progress-every 50 --report $M/logs/extract_${m}.report.json
