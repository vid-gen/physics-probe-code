#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmax_all ${OUTPUT_ROOT}/results/paco_full_videoprism_l/layerwise ${OUTPUT_ROOT}/results/paco_full_videoprism_l/heads/material_paco_layerwise
