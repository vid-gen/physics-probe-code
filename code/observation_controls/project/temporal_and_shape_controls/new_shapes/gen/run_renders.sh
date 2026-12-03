#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2
G=${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen
SUB=${DATA_ROOT}/genesis_new_shapes_pack/05_mass_batch_supplement
cd $G; hostname; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pids=""
for a in 0 1 2 3; do
  ( for k in $a $((a+4)); do /usr/bin/time -f "[time] s$k maxrss_kB=%M wall=%e" python generate_shape.py --plan plan_mass_shape.json --data $SUB/01_data --shard $k/8 2>&1 | grep -v "torch<2.8\|UserWarning\|warn(" > $G/render_logs/s${k}of8.log; done ) &
  pids="$pids $!"
done
wait $pids
n=$(ls $SUB/01_data/mass/*/episode_complete.json 2>/dev/null | wc -l)
echo "complete episodes: $n"
[ "$n" = 200 ] && date '+%F %T' > $G/RENDER_DONE
