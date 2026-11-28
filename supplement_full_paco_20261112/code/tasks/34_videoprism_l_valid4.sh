#!/bin/bash
set -uo pipefail
bash ${SUPP_CODE}/videoenc/run_readout.sh videoprism_l ${OUTPUT_ROOT}/features/videoprism_l/orig4 ${OUTPUT_ROOT}/results/paco_full_videoprism_l/valid4 ${OUTPUT_ROOT}/results/paco_full_videoprism_l/heads/material_paco_valid4 --min-hard 4 --union ${PROBE_REPO}/data/manifests/material_invalid_union_v2_valid4.json --final-readouts R3
