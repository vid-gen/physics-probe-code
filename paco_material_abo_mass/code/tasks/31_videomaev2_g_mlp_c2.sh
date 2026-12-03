#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/mlp L21,L22,L23,L24,L25,L26,L27,L28,L29,L30
