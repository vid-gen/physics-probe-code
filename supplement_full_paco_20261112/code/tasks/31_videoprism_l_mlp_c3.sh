#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videoprism_l/mlp L22,L23,L24,L25,L26,L27,L28
