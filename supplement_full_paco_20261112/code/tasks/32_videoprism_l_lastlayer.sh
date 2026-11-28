#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/fbmaxlast ${OUTPUT_ROOT}/results/paco_full_videoprism_l/lastlayer ${OUTPUT_ROOT}/results/paco_full_videoprism_l/heads/material_paco_lastlayer
