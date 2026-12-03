#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/layerwise ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/heads/material_paco_layerwise
