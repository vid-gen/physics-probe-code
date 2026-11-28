#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/mlp L11,L12,L13,L14,L15,L16,L17,L18,L19,L20
