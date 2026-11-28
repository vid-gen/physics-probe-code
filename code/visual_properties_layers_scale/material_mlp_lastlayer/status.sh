#!/bin/bash
M=${OUTPUT_ROOT}/release_image_encoders/material_mlp
cd $M
echo "== markers: $(ls M_DONE M_FAILED EXTRACT_ALL_DONE logs/LANE_*_DONE 2>/dev/null | tr '\n' ' ')"
[ -f M_FAILED ] && { echo "== M_FAILED:"; cat M_FAILED; }
echo "== chain pid $(cat logs/chain.pid 2>/dev/null) alive=$(kill -0 $(cat logs/chain.pid 2>/dev/null) 2>/dev/null && echo yes || echo no)"
echo "== M1: PASS $(ls m1/*.PASS 2>/dev/null | wc -l)/12  FAIL $(ls m1/*.FAIL 2>/dev/null | wc -l)"
echo "== MLP units DONE $(ls mlp/*/*/*/DONE 2>/dev/null | wc -l)/144  FAILED $(ls mlp/*/*/*/FAILED 2>/dev/null | wc -l)  locks $(ls locks 2>/dev/null | wc -l)"
echo "== lanes:"; tail -n 2 logs/lane_A.log logs/lane_B.log 2>/dev/null | grep -v "^$"
echo "== recent units:"; grep -h "\[M2\]" logs/worker_*.log 2>/dev/null | sort | tail -n 4 | cut -c1-160
grep -l Traceback logs/worker_*.log logs/extract_*.log 2>/dev/null | sed 's/^/== has Traceback: /'
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
