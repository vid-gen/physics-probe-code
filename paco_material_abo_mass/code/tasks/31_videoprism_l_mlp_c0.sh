#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videoprism_l/mlp L01,L02,L03,L04,L05,L06,L07
