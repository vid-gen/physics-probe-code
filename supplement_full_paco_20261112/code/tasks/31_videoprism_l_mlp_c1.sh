#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videoprism_l/mlp L08,L09,L10,L11,L12,L13,L14
