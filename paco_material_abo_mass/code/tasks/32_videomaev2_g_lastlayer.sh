#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmaxlast ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/lastlayer ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/heads/material_paco_lastlayer
