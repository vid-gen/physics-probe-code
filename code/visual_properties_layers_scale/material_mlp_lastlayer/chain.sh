#!/bin/bash
source ${VPLS_CODE}/material_mlp_lastlayer/env.sh
cd $M
if [ -f logs/chain.pid ] && kill -0 $(cat logs/chain.pid) 2>/dev/null; then echo "chain already running pid=$(cat logs/chain.pid)"; exit 0; fi
echo $$ > logs/chain.pid
[ -f M_DONE ] && { echo "M_DONE already exists"; exit 0; }
if pgrep -f "m2_mlp.py worker" >/dev/null || pgrep -f extract_lane.sh >/dev/null; then echo "leftover worker/lane processes; clean them up first"; exit 1; fi
[ -f M_FAILED ] && mv M_FAILED logs/M_FAILED.prev_$(date +%m%d_%H%M%S)
rm -rf locks EXTRACT_ALL_DONE
NW1=${NW1:-3}; NW2=${NW2:-3}
echo "[$(date +%T)] chain started pid=$$ host=$(hostname)"
$MS/extract_lane.sh A qwen25vl_7b_vision dinov3_vits16 dinov3_vitb16 siglip2_base_512 mae_vitl16 dinov2_vitl14 \
    --wait-file $M/logs/LANE_B_DONE dinov3_vit7b16 > logs/lane_A.log 2>&1 &
pA=$!
$MS/extract_lane.sh B dinov3_vitl16 siglip2_so400m_naflex siglip2_so400m_512 siglip2_so400m_naflex1024 dinov3_vith16plus \
    > logs/lane_B.log 2>&1 &
pB=$!
: > logs/workers.pids
for i in $(seq 0 $((NW1-1))); do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python $MS/m2_mlp.py worker --wid $i > logs/worker_$i.log 2>&1 &
  echo $! >> logs/workers.pids
done
wait $pA; rA=$?; wait $pB; rB=$?
echo "[$(date +%T)] extraction lanes finished A=$rA B=$rB"
if [ $rA -eq 0 ] && [ $rB -eq 0 ]; then
  date +%F_%T > EXTRACT_ALL_DONE
  for i in $(seq $NW1 $((NW1+NW2-1))); do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python $MS/m2_mlp.py worker --wid $i > logs/worker_$i.log 2>&1 &
    echo $! >> logs/workers.pids
  done
else
  [ -f M_FAILED ] || echo "extraction lane failed A=$rA B=$rB" >> M_FAILED
fi
wait
echo "[$(date +%T)] all workers exited"
python $MS/m2_summarize.py > logs/summarize.log 2>&1
rc=$?
tail -n 5 logs/summarize.log
if [ $rc -eq 0 ] && [ ! -f M_FAILED ]; then date +%F_%T > M_DONE; echo "[$(date +%T)] M_DONE"
else [ -f M_FAILED ] || echo "summarize rc=$rc (some units unfinished/failed, see logs/summarize.log)" >> M_FAILED; echo "[$(date +%T)] M_FAILED"; fi
