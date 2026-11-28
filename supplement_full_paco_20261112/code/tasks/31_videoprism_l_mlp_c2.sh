#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videoprism_l/mlp L15,L16,L17,L18,L19,L20,L21
