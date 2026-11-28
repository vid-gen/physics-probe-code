#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_mlp.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/mlp L01,L02,L03,L04,L05,L06,L07,L08,L09,L10
