#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videomaev2_g ${OUTPUT_ROOT}/features/videomaev2_g/orig4 ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/valid4 ${OUTPUT_ROOT}/results/paco_full_videomaev2_g/heads/material_paco_valid4 --min-hard 4 --union ${PROBE_REPO}/data/manifests/material_invalid_union_v2_valid4.json --final-readouts R3
