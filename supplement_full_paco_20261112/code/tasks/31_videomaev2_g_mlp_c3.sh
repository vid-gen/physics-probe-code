#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/mlp L31,L32,L33,L34,L35,L36,L37,L38,L39,L40
